Create parcel-level crop labels from the field surveys.

Write `/app/out/parcel_labels.csv` as a UTF-8 CSV with header `parcel_id,label,n_points,campaign`, one row per labeled parcel, sorted by `parcel_id`. Campaign is the integer 1 or 2 and `n_points` is the number of qualifying points in the chosen campaign, including votes for other classes.

Reproject the survey points from EPSG:4326 to EPSG:3035. Repair parcel geometries with Shapely `make_valid`, then shrink them by 10 metres. A point qualifies for every parcel whose shrunken geometry strictly contains it, provided its `gps_accuracy_m` is at most 15 and its mapped class is not `ignore`. Use campaign 2 whenever it has qualifying points for a parcel, otherwise campaign 1. Within that campaign choose the class with most points; break ties by the latest date among each class's points, then by lexicographically smallest class name. Omit parcels without qualifying points.

Inputs are `/app/parcels.gpkg`, `/app/crop_codes.csv`, and `/app/survey/campaign1.csv` and `campaign2.csv`. Dates are ISO calendar dates. GeoPandas, Shapely and pyproj are installed.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
