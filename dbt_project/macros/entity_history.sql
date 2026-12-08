{#
  entity_history(entity, p, recent_days, volume_days)

  Point-in-time ("as of purchase") history for any entity (seller, category, route, ...).
  Reads from a CTE named `base` that must expose:
      order_id, purchase_ts, delivered_ts (epoch seconds), is_eligible (bool),
      late (0/1), delivery_days, plus the column/expression passed as `entity`.

  Method: build a time-ordered stream of events per entity:
      - a PURCHASE event at purchase_ts      (one per order, all orders)
      - a DELIVERY event at delivered_ts     (only for eligible orders, label known at that time)
  and use running window sums over the stream. A purchase therefore only "sees"
  deliveries that completed STRICTLY before it (delivery ts is shifted by +1 ms, so an
  event at the exact same second is excluded). Its own delivery always lies after its
  own purchase, so the label can never leak. Cost is O(n log n), not O(n^2).

  Output columns (all coalesced to 0), prefixed with p:
      p_n_all, p_late_all, p_days_all      deliveries completed before purchase (all time)
      p_n_rec, p_late_rec, p_days_rec      same, restricted to the last `recent_days` days
      p_purch_rec                          orders PLACED in the last `volume_days` days (load)
#}
{% macro entity_history(entity, p, recent_days, volume_days) %}
select
    order_id,
    coalesce(n_all, 0)     as {{ p }}_n_all,
    coalesce(late_all, 0)  as {{ p }}_late_all,
    coalesce(days_all, 0)  as {{ p }}_days_all,
    coalesce(n_rec, 0)     as {{ p }}_n_rec,
    coalesce(late_rec, 0)  as {{ p }}_late_rec,
    coalesce(days_rec, 0)  as {{ p }}_days_rec,
    coalesce(purch_rec, 0) as {{ p }}_purch_rec
from (
    select
        order_id,
        is_delivery,
        is_target,
        sum(is_delivery)     over w_all as n_all,
        sum(late)            over w_all as late_all,
        sum(days)            over w_all as days_all,
        sum(is_delivery)     over w_rec as n_rec,
        sum(late)            over w_rec as late_rec,
        sum(days)            over w_rec as days_rec,
        sum(1 - is_delivery) over w_vol as purch_rec
    from (
        select
            order_id,
            {{ entity }}                                   as entity,
            purchase_ts                                    as ts,
            0                                              as is_delivery,
            0                                              as late,
            0                                              as days,
            case when is_eligible then 1 else 0 end        as is_target
        from base
        union all
        select
            order_id,
            {{ entity }}                                   as entity,
            delivered_ts + 0.001                           as ts,
            1                                              as is_delivery,
            late                                           as late,
            delivery_days                                  as days,
            0                                              as is_target
        from base
        where is_eligible
    ) ev
    window
        w_all as (partition by entity order by ts
                  range between unbounded preceding and current row),
        w_rec as (partition by entity order by ts
                  range between {{ recent_days * 86400 }} preceding and current row),
        w_vol as (partition by entity order by ts
                  range between {{ volume_days * 86400 }} preceding and 1 preceding)
) t
where is_delivery = 0 and is_target = 1
{% endmacro %}