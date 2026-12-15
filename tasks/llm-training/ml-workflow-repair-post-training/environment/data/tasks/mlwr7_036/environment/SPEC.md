# Reading-order rules

For each export, traverse pages, blocks, lines and words in array order, retaining words whose confidence is at least 0.3. The page dimensions are `[height, width]`; geometry contains top-left and bottom-right relative coordinates. Multiply x by width and y by height before other calculations. Ignore the original block and line grouping.

Intersect each word's horizontal interval with the middle third of the page. Merge overlapping intervals there. The complementary intervals are gaps. If a gap is at least 4% of page width and has at least one retained word wholly to each side, choose the widest such gap, breaking ties by the smaller left endpoint. Its midpoint separates columns 0 and 1. Otherwise all words are in column 0.

Within each column, make an undirected graph whose vertices are words. Connect two words if the height of their vertical intersection is at least half the smaller word height. Each connected component is a line. Order words by left x, then top y, then their traversal order. Join their values with one ASCII space. A line's box is the union of its word boxes, with each coordinate rounded to the nearest integer, halfway values away from zero. Order lines in each column by unrounded top y, then left x, then the earliest traversal order. Emit column 0 before column 1, and number lines starting at zero independently in each column.

For example, on a 1000 by 1000 page, words `A`, `B`, `C` have boxes `[100,100,150,120]`, `[160,101,200,121]`, `[100,140,130,160]`; words `D`, `E`, `F`, `G` have boxes `[700,100,740,120]`, `[750,100,790,120]`, `[700,140,740,160]`, `[750,140,790,160]`. All have confidence 1. The result is column 0 lines `A B`, `C`, then column 1 lines `D E`, `F G`.
