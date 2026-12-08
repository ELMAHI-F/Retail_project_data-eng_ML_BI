-- Fails (returns rows) if a history feature differs from a brute-force recomputation
-- that uses ONLY the same seller's orders delivered strictly before the purchase.
-- A deterministic ~0.25% sample of orders is checked, so the test stays cheap.
with sample as (
    select order_id, primary_seller_id, seller_n_orders, seller_late_cnt
    from {{ ref('ml_late_features') }}
    where mod(abs(hashtext(order_id)), 400) = 0
),
others as (
    select m.order_id, m.primary_seller_id, m.label_is_late, o.delivered_at
    from {{ ref('ml_late_features') }} m
    join {{ ref('stg_orders') }} o on o.order_id = m.order_id
),
brute as (
    select
        s.order_id,
        count(x.order_id)                   as n_brute,
        coalesce(sum(x.label_is_late), 0)   as late_brute
    from sample s
    join {{ ref('stg_orders') }} cur on cur.order_id = s.order_id
    left join others x
           on x.primary_seller_id = s.primary_seller_id
          and x.order_id <> s.order_id
          and x.delivered_at < cur.purchased_at
    group by s.order_id
)
select s.order_id, s.seller_n_orders, b.n_brute, s.seller_late_cnt, b.late_brute
from sample s
join brute b on b.order_id = s.order_id
where s.seller_n_orders <> b.n_brute
   or s.seller_late_cnt <> b.late_brute