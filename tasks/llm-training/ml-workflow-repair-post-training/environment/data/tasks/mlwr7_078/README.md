# Return aggregation

The archive contains short reinforcement-learning runs, including incomplete attempts and reruns. The requested result selects the latest complete run for each seed and task, normalizes its final return, and aggregates the resulting matrices using an interquartile mean and stratified bootstrap intervals. A configuration with a missing run is identified separately. The reference solution walks the archive, constructs the matrices, and computes the result with the installed statistical library.
