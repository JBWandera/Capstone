# 9. Limitations and next steps

## What the results do not show yet

* **No hand checked Ugandan test set.** All reported scores come from South African dashcam frames and public phone photo datasets. The Uganda street scan shows where the model flags damage on 3,200 Kampala and upcountry photos, but nobody has checked those detections box by box, so they are not an accuracy figure. Labelling a few hundred of them is the most valuable next step.
* **Boxes, not severity.** The model says where a pothole is, not how deep or dangerous. Only 1,343 potholes in the data have outlines, all from one source: too few for a trustworthy severity model.
* **Label consistency.** The public datasets disagree on what one pothole is (one box over a cluster of broken asphalt, or many). This caps mAP50:95 and drives most false alarms on close-up photos.
* **Daylight, dry roads.** The training data is mostly clear daytime footage. Night, rain, flooded potholes and dust were not tested.
* **One count per pass.** The tracker counts a pothole once per sighting run. Driving the same road twice logs it twice; reports from many users are not merged yet.
* **GPS accuracy.** A phone's GPS is typically good to 5 to 15 m, enough for a repair crew to find a pothole on a street, not to the exact lane.

## Next steps

1. **Label the Ugandan photos** the scan flagged (and a random sample it did not), to measure precision and recall on Ugandan roads. The pipeline for this exists (`notebooks/04_uganda_holdout.ipynb`, Roboflow upload with pre-labels).
2. **Fine-tune on Ugandan data** once labelled, then re-run notebook 07 with a Uganda column.
3. **Severity:** collect outlines (or depth from stereo or LiDAR phones) and train RF-DETR Seg.
4. **Shared map:** an opt-in backend (for example Postgres with PostGIS) that merges reports from many phones into one deduplicated map for a city's engineers.
5. **Partner pilot:** a short trial with a road authority or a boda boda fleet, measuring how many confirmed potholes per kilometre the app finds.
