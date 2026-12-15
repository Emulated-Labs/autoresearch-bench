# Interrupted training trace

A synthetic batch log models an interrupted Keras training run. Find the last backup position before the restart. A solution can count the first session's records to locate its last save. The included callback is Keras 3.8.0's implementation.
