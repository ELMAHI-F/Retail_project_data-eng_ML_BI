select
    d::date                          as date_day,
    extract(year from d)::int        as year,
    extract(month from d)::int       as month,
    extract(quarter from d)::int     as quarter,
    to_char(d, 'YYYY-MM')            as year_month,
    trim(to_char(d, 'Day'))          as day_name,
    extract(isodow from d) in (6, 7) as is_weekend
from generate_series(timestamp '2016-09-01', timestamp '2018-12-31', interval '1 day') as d