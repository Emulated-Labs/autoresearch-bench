# Parcel survey labeling

Produce a crop label for each parcel with a qualifying field observation. Parcel shapes come from the Portugal 2021 EuroCrops release, reprojected and modified to add holes and invalid rings. The observations and code map are synthetic. Spatial erosion, geometry repair, observation quality, campaign precedence and class voting all affect the result.

One solution repairs and erodes the parcel geometries, projects and filters each survey, spatially joins points to parcels, aggregates the votes per campaign, and applies the precedence and tie rules.
