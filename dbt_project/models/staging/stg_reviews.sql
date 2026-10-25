select order_id, review_score
from (
    select order_id, review_score,
           row_number() over (partition by order_id
                              order by review_answer_timestamp desc, review_id) as rn
    from {{ source('raw', 'order_reviews') }}
    where review_score between 1 and 5
) t
where rn = 1