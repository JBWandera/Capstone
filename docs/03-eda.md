# 3. Exploratory data analysis

Notebook: [`03_eda`](../notebooks/03_eda.ipynb).

The EDA was done to decide what to build, not to describe the data for its own sake. Each finding below ends with the decision it led to.

## 3.1 Volume

![Images per split and source, potholes per image](figures/eda_volume.png)

The dashcam source dominates by image count, and 39% of all images (2,270 of 5,892) contain no pothole, almost all of them dashcam frames.

*Decision:* keep the pothole free frames. They teach the model what not to flag: shadows, patches, manholes and road markings.

## 3.2 Pothole size at the model's input (the key finding)

![Pothole size at the model input, and the effect of input resolution](figures/eda_pothole_size.png)

At a 560 px model input, **98% of the dashcam potholes are small** (under 32 x 32 px), with a median of about 9 px. Raising the input to 704 px barely helps: 95% stay small. The phone photo sources are the opposite: mostly medium and large potholes.

This explains the original model's weakness better than any training setting: it had almost never seen a distant pothole.

*Decision:* report every result per source and per size, and test two remedies: a higher input resolution (experiment E3) and a **road band crop** (E4).

## 3.3 Where potholes sit, and their shape

![Box centres and aspect ratios per source](figures/eda_position_shape.png)

In dashcam frames, pothole centres sit in a narrow horizontal band, between about 45% and 60% of the image height. The sky above and the dashboard below never contain potholes. Dashcam potholes are also wide and flat (width over height peaks near 3.5, against about 1.3 for phone photos), because the road is seen at a low angle.

*Decision:* the road band crop. Cutting the band from 35% to 75% of the height before the square resize makes every pothole about twice as tall to the model, at no extra cost. For a product this is sound: a pothole 40 m ahead is seen again 20 m ahead a second later, so the app only has to catch it once, at a usable size.

## 3.4 Image quality, and the Ugandan photos

![Brightness, contrast and sharpness per source](figures/eda_image_quality.png)

In contrast and sharpness, the Ugandan Mapillary photos sit close to the South African dashcam frames and far from the Roboflow phone photos.

*Decision:* the African dashcam data is the most relevant training source for Ugandan roads. Without it, the model would mostly learn close-up phone photos.

![Kampala photo locations, coloured by year](figures/eda_kampala_coverage.png)

The Kampala photos spread across the city's main corridors, not one road, which makes them a fair sample for the Uganda scan.

## 3.5 Outlines

Only 1,343 potholes have real outlines (polygons), all from one source; the rest are boxes.

*Decision:* detection with boxes first. Severity from outlines (a segmentation model) is left as future work rather than trained on a thin, single source subset.
