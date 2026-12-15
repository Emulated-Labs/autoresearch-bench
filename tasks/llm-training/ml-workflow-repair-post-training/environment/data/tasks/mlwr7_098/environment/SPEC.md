# Change-point measures

Each CSV has a `value` header and one sample per subsequent row. Its number of rows is n. A JSON annotation object maps each series ID to a list of annotators' breakpoint lists. Each detection JSON maps the same IDs to one breakpoint list. Lists are sorted, distinct integer indices in 1..n and end in n. Index p denotes the boundary before sample p, using zero-based samples. Remove the final n from every list before measuring. The implicit boundaries 0 and n define half-open segments.

For one annotator and one detector, form all (distance, detection, annotation) triples whose distance is at most 5. Sort the triples lexicographically and traverse them, accepting a triple only if neither endpoint has already been accepted. Let T be the number accepted, A the number of annotation points, and D the number of detections. F1 is 2T/(A+D), except it is 1 when A and D are both zero. The series F1 is the maximum of the annotators' F1 values.

For covering, let each true segment S be compared to every detected segment P using Jaccard |S intersect P| / |S union P|, with lengths measured in samples. An annotator's covering is the sum over its true segments of |S| times the maximum Jaccard, divided by n. The series covering is the arithmetic mean of those values over all annotators. The reported values are the arithmetic means of the series F1 and covering values respectively over `/app/series/`.

For example, n=10, annotations [[4,10],[10]], detections [5,10]: F1 is 1 and covering is (0.82 + 0.5)/2 = 0.66.

For the three series in `/app/practice/`, the aggregate values are:

| setting | mean_f1 | mean_covering |
|---|---:|---:|
| binseg | 0.5379 | 0.4886 |
| pelt_high | 0.5755 | 0.5867 |
| pelt_low | 0.4933 | 0.5199 |
