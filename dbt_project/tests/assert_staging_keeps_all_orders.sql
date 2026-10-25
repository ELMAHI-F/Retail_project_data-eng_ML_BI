select 1
where (select count(*) from {{ ref('stg_orders') }})
   <> (select count(*) from {{ source('raw', 'orders') }})