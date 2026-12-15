# Region overlap and image ranking

For each detector, resize its map to mask size by nearest-neighbour replication: output pixel (y,x) takes input (floor(y*h/128), floor(x*w/128)), for map height h and width w. Each nonzero mask pixel is defective. Its defect regions are maximal 8-connected components within that image.

Consider thresholds in descending order at every distinct resized map value. A pixel is predicted defective if its score is at least the threshold. Begin with the point (FPR, PRO) = (0, 0), before any pixels are predicted. FPR is the number of predicted normal pixels divided by the number of normal pixels across all images. PRO is the unweighted mean, over all defect regions across all images, of the fraction of each region predicted defective. Include the point after all pixels sharing a threshold are added simultaneously.

Traverse points in threshold order. Integrate PRO against FPR by trapezoids from FPR 0 to 0.3. At the first segment crossing 0.3, linearly interpolate PRO to FPR 0.3 and stop. Vertical segments contribute zero area. Divide the resulting area by 0.3.

An image is positive if its mask contains a defective pixel. Its image score is the maximum of its resized map. Image AUROC is the fraction of positive-negative image pairs where the positive score is larger, plus half the fraction where scores tie.
