# The dataset

Two one-photon miniscope movies of the same kind of recording. `train/` holds `video.tif`, `acquisition.txt` and `ground_truth/`, the movie's true cells, whose `README.txt` describes every array. `test/` holds `video.tif` and `acquisition.txt`. It is the graded movie, and its true cells are held out.

`ground_truth/config.json` holds the video settings the metric reads. A folder of your own in the same format, with the same `config.json`, scores predictions against a ground truth you make yourself.
