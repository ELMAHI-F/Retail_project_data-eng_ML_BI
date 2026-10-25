select seller_id, seller_city, seller_state
from {{ source('raw', 'sellers') }}