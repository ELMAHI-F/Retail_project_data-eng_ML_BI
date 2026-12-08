{#
  ml_late_features : one row per delivered order, features known AT PURCHASE TIME only.
  Label: label_is_late (actual delivery later than the promised date).

  History features (seller / category / route / destination / platform) come from the
  entity_history macro: they only use deliveries completed strictly before the purchase.
  Rates are smoothed (Bayesian shrinkage) so that entities with little history stay
  close to the global rate instead of producing 0% / 100% noise.
#}
{% set K_ALL = 20 %}
{% set K_REC = 10 %}

with item_lines as (
    select
        i.order_id,
        i.seller_id,
        p.category,
        i.price,
        i.freight_value,
        p.product_weight_g,
        rp.product_length_cm * rp.product_height_cm * rp.product_width_cm as volume_cm3
    from {{ ref('stg_order_items') }} i
    join {{ ref('stg_products') }} p on i.product_id = p.product_id
    left join {{ source('raw', 'products') }} rp on i.product_id = rp.product_id
),

items as (
    select
        order_id,
        sum(price)                    as price,
        sum(freight_value)            as freight,
        count(*)                      as n_items,
        sum(product_weight_g)         as weight_g,
        sum(volume_cm3)               as volume_cm3,
        count(distinct seller_id)     as n_sellers,
        count(distinct category)      as n_categories
    from item_lines
    group by order_id
),

-- primary seller / category = the one carrying the most revenue in the order
primary_seller as (
    select order_id, seller_id
    from (
        select order_id, seller_id,
               row_number() over (partition by order_id
                                  order by sum(price) desc, seller_id) as rn
        from item_lines
        group by order_id, seller_id
    ) t
    where rn = 1
),

primary_category as (
    select order_id, category
    from (
        select order_id, category,
               row_number() over (partition by order_id
                                  order by sum(price) desc, category) as rn
        from item_lines
        group by order_id, category
    ) t
    where rn = 1
),

-- every order (any status) with its entities; is_eligible = usable training row / delivery event
base as (
    select
        o.order_id,
        o.purchased_at,
        o.estimated_delivery_at,
        (o.estimated_delivery_at::date - o.purchased_at::date) as estimated_days,
        extract(epoch from o.purchased_at)::double precision  as purchase_ts,
        extract(epoch from o.delivered_at)::double precision  as delivered_ts,
        ps.seller_id                                          as seller_id,
        pc.category                                           as category,
        s.seller_state                                        as seller_state,
        c.customer_state                                      as dest,
        s.seller_state || '>' || c.customer_state             as route,
        (o.order_status = 'delivered'
         and o.has_valid_dates
         and f.is_late is not null)                           as is_eligible,
        coalesce(f.is_late, 0)                                as late,
        coalesce(f.delivery_days, 0)                          as delivery_days,
        f.is_late                                             as label
    from {{ ref('stg_orders') }} o
    join {{ ref('stg_customers') }} c  on o.customer_id = c.customer_id
    join primary_seller ps             on o.order_id = ps.order_id
    join primary_category pc           on o.order_id = pc.order_id
    join {{ ref('stg_sellers') }} s    on ps.seller_id = s.seller_id
    left join {{ ref('fct_orders') }} f on o.order_id = f.order_id
),

joined as (
    select
        b.order_id,
        b.purchased_at,
        b.estimated_delivery_at,
        b.estimated_days,
        b.seller_id,
        b.category,
        b.seller_state,
        b.dest,
        b.label
        {% for p in ['s', 'c', 'r', 'd', 'g'] %}
        {% for m in ['n_all', 'late_all', 'days_all', 'n_rec', 'late_rec', 'days_rec', 'purch_rec'] %}
        , {{ p }}.{{ p }}_{{ m }}
        {% endfor %}
        {% endfor %}
    from base b
    left join ({{ entity_history('seller_id', 's', 90, 14) }}) s on b.order_id = s.order_id
    left join ({{ entity_history('category',  'c', 90, 14) }}) c on b.order_id = c.order_id
    left join ({{ entity_history('route',     'r', 90, 14) }}) r on b.order_id = r.order_id
    left join ({{ entity_history('dest',      'd', 30,  7) }}) d on b.order_id = d.order_id
    left join ({{ entity_history("'all'",     'g', 30,  7) }}) g on b.order_id = g.order_id
    where b.is_eligible
),

-- global running averages = the prior used for shrinkage (also time-causal)
with_prior as (
    select
        j.*,
        j.g_late_all::double precision / nullif(j.g_n_all, 0) as p_late,
        j.g_days_all::double precision / nullif(j.g_n_all, 0) as p_days
    from joined j
),

-- level 1: all-time rates shrunk toward the global prior
sm1 as (
    select
        w.*
        {% for p in ['s', 'c', 'r', 'd'] %}
        , ({{ p }}_late_all + {{ K_ALL }} * p_late) / ({{ p }}_n_all + {{ K_ALL }}) as {{ p }}_late_sm
        , ({{ p }}_days_all + {{ K_ALL }} * p_days) / ({{ p }}_n_all + {{ K_ALL }}) as {{ p }}_days_sm
        {% endfor %}
    from with_prior w
),

-- level 2: recent rates shrunk toward the entity's own all-time rate
sm2 as (
    select
        m.*
        {% for p in ['s', 'c', 'r', 'd'] %}
        , ({{ p }}_late_rec + {{ K_REC }} * {{ p }}_late_sm) / ({{ p }}_n_rec + {{ K_REC }}) as {{ p }}_late_rec_sm
        , ({{ p }}_days_rec + {{ K_REC }} * {{ p }}_days_sm) / ({{ p }}_n_rec + {{ K_REC }}) as {{ p }}_days_rec_sm
        {% endfor %}
        , (g_late_rec + {{ K_REC }} * p_late) / (g_n_rec + {{ K_REC }}) as g_late_rec_sm
        , (g_days_rec + {{ K_REC }} * p_days) / (g_n_rec + {{ K_REC }}) as g_days_rec_sm
    from sm1 m
)

select
    x.order_id,
    x.purchased_at::date                                   as order_date,
    x.seller_id                                            as primary_seller_id,   -- kept for tests, not a feature

    -- calendar
    extract(isodow from x.purchased_at)::int               as purchase_dow,
    extract(month  from x.purchased_at)::int               as purchase_month,
    extract(week   from x.purchased_at)::int               as purchase_week,
    extract(hour   from x.purchased_at)::int               as purchase_hour,
    x.estimated_days,

    -- geography
    x.dest                                                 as customer_state,
    x.seller_state,
    x.category                                             as main_category,
    (x.seller_state = x.dest)::int                          as same_state,

    -- order content
    it.price,
    it.freight,
    it.n_items,
    it.weight_g,
    it.volume_cm3,
    it.n_sellers,
    it.n_categories,
    it.freight / nullif(it.price, 0)                       as freight_to_price_ratio,
    it.weight_g / nullif(it.n_items, 0)                    as avg_item_weight_g,

    -- seller history
    x.s_n_all                                              as seller_n_orders,
    x.s_late_all                                           as seller_late_cnt,     -- raw count, used by the leakage test
    x.s_late_sm                                            as seller_late_rate,
    x.s_late_rec_sm                                        as seller_late_rate_recent,
    x.s_days_sm                                            as seller_avg_days,
    x.s_purch_rec                                          as seller_orders_14d,

    -- category history
    x.c_late_sm                                            as category_late_rate,
    x.c_late_rec_sm                                        as category_late_rate_recent,
    x.c_days_sm                                            as category_avg_days,

    -- route (seller state > customer state) history
    x.r_n_all                                              as route_n_orders,
    x.r_late_sm                                            as route_late_rate,
    x.r_late_rec_sm                                        as route_late_rate_recent,
    x.r_days_sm                                            as route_avg_days,
    x.r_purch_rec                                          as route_orders_14d,

    -- destination history
    x.d_late_sm                                            as dest_late_rate,
    x.d_late_rec_sm                                        as dest_late_rate_recent,
    x.d_days_sm                                            as dest_avg_days,
    x.d_purch_rec                                          as dest_orders_7d,

    -- platform-wide state (carrier congestion / seasonality / drift)
    x.g_late_rec_sm                                        as platform_late_rate_30d,
    x.g_days_rec_sm                                        as platform_avg_days_30d,
    x.g_purch_rec                                          as platform_orders_7d,

    -- how generous is the promise compared with what is usually delivered?
    (x.estimated_days - x.r_days_sm)                   as slack_vs_route,
    (x.estimated_days - x.s_days_sm)                   as slack_vs_seller,
    (x.estimated_days - x.d_days_sm)                   as slack_vs_dest,

    -- label
    x.label                                                as label_is_late

from sm2 x
join items it on x.order_id = it.order_id