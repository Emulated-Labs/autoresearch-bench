# Graph construction

Read `retail.csv` as CSV with string fields `invoice`, `stock_code`, `quantity`, `customer`, `country`. Discard a row if its invoice starts with uppercase `C`, its integer quantity is non-positive, its customer is empty, or its stock code does not match the ASCII regular expression `[0-9]{5}[A-Z]?` in full. Keep duplicate rows; each contributes its quantity and one country occurrence.

From the remaining rows, remove products purchased by fewer than two distinct customers, based on these rows. Perform this filter once. Remove their rows. The remaining distinct customers, products and countries are the nodes. Assign IDs independently for each type, starting at zero in ascending Unicode code-point order of the raw strings.

For each distinct customer-product pair, create one bought edge with quantity equal to the sum of its remaining rows. For each customer, create one lives_in edge to its most frequent country among its remaining rows; break ties by the smallest country string in Unicode code-point order. Include the reversal of every edge, carrying the same quantity for bought edges. No other edges are present.
