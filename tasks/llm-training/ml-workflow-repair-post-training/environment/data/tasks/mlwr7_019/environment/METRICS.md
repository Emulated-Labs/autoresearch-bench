# Ranking calculation

For each user, sort interactions by timestamp. The first floor(0.8n) rows are training, the next floor(0.1n) rows are validation, and the remainder are test, where n is that user's number of interactions. For example, with 20 interactions, the split has 16 training, 2 validation and 2 test rows.

For each model and user, sort the model's rows by numeric rank. Remove items present in training or validation, then take at most the first 10 remaining items. For example, if the history is {A, B} and the ranking is [A, C, B, D], the filtered ranking is [C, D].

Treat test items as a set. Recall is the number of retrieved test items divided by the number of test items. DCG is the sum of 1/log2(rank+1) for each retrieved test item, using its one-based rank in the filtered ranking. Ideal DCG is the sum of 1/log2(rank+1) for ranks 1 through min(10, number of test items). NDCG is DCG divided by ideal DCG. Reciprocal rank is 1 divided by the rank of the first retrieved test item, or zero if there is none. For example, if the test set is {C, E} and the filtered ranking begins [D, C, F], recall is 1/2, DCG is 1/log2(3), ideal DCG is 1 + 1/log2(3), and reciprocal rank is 1/2.

For each model, average each metric across users with a nonempty test set, then round to six decimal places. For example, values 0.5 and 1 average to 0.750000.
