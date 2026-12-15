# Benefit decomposition

For each row, predict 1 if its score is at least the model's threshold, otherwise 0. For example, a score of 0.5 at threshold 0.5 predicts 1. The benefit is prediction minus `label` plus 1; for example prediction 0 and label 1 give benefit 0.

Let μ be the mean benefit across all rows. For any value x, define f(x) = (x/μ) ln(x/μ), with f(0) = 0 and ln the natural logarithm. The total is the mean of f(benefit). For example, benefits 1 and 2 have μ = 1.5 and total [f(1) + f(2)] / 2.

For each group, calculate its mean benefit. The between component is the mean of f(group mean) over rows, assigning each row its group's mean. For example, if a group of two has mean 1 and a group of one has mean 2, between is [2f(1) + f(2)] / 3. The within component is total minus between.
