#!/bin/sh
set -eu
cd "${APP_DIR:-/app}"
mkdir -p out
python3 - <<'PY'
import geopandas as gpd
import pandas as pd
from shapely import make_valid
p = gpd.read_file('parcels.gpkg')
p.geometry = p.geometry.map(make_valid).buffer(-10)
codes = pd.read_csv('crop_codes.csv')
results=[]
for campaign in (1,2):
    s = pd.read_csv(f'survey/campaign{campaign}.csv').merge(codes, on='crop_code', how='left')
    s = s[(s.gps_accuracy_m <= 15) & (s.label != 'ignore')].copy()
    s = gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s.lon,s.lat), crs=4326).to_crs(3035)
    j = gpd.sjoin(s, p[['parcel_id','geometry']], how='inner', predicate='within')
    stats = j.groupby(['parcel_id','label'], as_index=False).agg(votes=('label','size'), latest=('date','max'))
    stats = stats.sort_values(['parcel_id','votes','latest','label'], ascending=[True,False,False,True])
    winners = stats.drop_duplicates('parcel_id')[['parcel_id','label']]
    counts = j.groupby('parcel_id').size().rename('n_points').reset_index()
    winners = winners.merge(counts, on='parcel_id'); winners['campaign']=campaign
    results.append(winners)
r = pd.concat(results).sort_values('campaign').drop_duplicates('parcel_id',keep='last').sort_values('parcel_id')
r.to_csv('out/parcel_labels.csv', index=False, lineterminator='\n')
PY
