SELECT *
FROM VECTOR_SEARCH(
    TABLE `my_dataset.incidents`,
    'embedding',
    (SELECT @query_embedding AS embedding),
    top_k => 5,
    distance_type => 'COSINE',
    options => '{"use_brute_force": true}'
);