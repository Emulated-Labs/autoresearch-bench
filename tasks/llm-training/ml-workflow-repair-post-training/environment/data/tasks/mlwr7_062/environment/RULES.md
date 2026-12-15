# Release values

Helm starts with the chart's values.yaml, then applies the values files from left to right, then the command-line setting. A later value replaces an earlier value at the same key. For example, if a file sets `size: 3` after `size: 2`, the result is 3.

Maps merge by key. For example, applying `box: {width: 4}` to `box: {width: 2, height: 8}` keeps `height: 8` and changes `width` to 4.
