# Temporal ranking reconstruction

The provided interaction stream and raw model rankings allow a historical split to be reconstructed before calculating ranking metrics. The solution groups the rows by user, performs the stable temporal split, filters historical items from each ranking, and aggregates the three metrics over users. Duplicate interactions are interpreted as sets within each split.
