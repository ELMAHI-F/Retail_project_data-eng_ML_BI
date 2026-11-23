
with items as (

    select
        order_id,
        sum(price) as items_revenue,
        sum(freight_value) as freight,
        count(*) as n_items

    from {{ ref('stg_order_items') }}
    group by order_id

),

pay as (

    select
        order_id,
        sum(payment_value) as paid

    from {{ ref('stg_payments') }}
    group by order_id

),

rev as (

    select
        order_id,
        avg(review_score) as review_score

    from {{ ref('stg_reviews') }}
    group by order_id

)

select
    o.order_id,
    o.customer_id,
    c.customer_unique_id,

    o.purchased_at::date as order_date,
    o.order_status,

    i.items_revenue,
    i.freight,
    i.n_items,

    p.paid,
    r.review_score,

    -- Actual delivery duration in calendar days
    case
        when o.has_valid_dates
         and o.purchased_at is not null
         and o.delivered_at is not null
         and o.estimated_delivery_at is not null
        then
            o.delivered_at::date - o.purchased_at::date
    end as delivery_days,

    -- Target: late if delivered AFTER estimated delivery DATE
    case
        when o.has_valid_dates
         and o.purchased_at is not null
         and o.delivered_at is not null
         and o.estimated_delivery_at is not null
        then
            case
                when o.delivered_at::date >
                     o.estimated_delivery_at::date
                then 1
                else 0
            end
    end as is_late

from {{ ref('stg_orders') }} o

join {{ ref('stg_customers') }} c
    on o.customer_id = c.customer_id

left join items i
    on o.order_id = i.order_id

left join pay p
    on o.order_id = p.order_id

left join rev r
    on o.order_id = r.order_id
