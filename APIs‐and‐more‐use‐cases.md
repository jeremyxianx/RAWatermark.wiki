# APIs for RAW

## 1. Adjust the watermark strength

In this section, we demonstrate how to adjust the strength of the watermark. 

First, we initialize the RAWatermark instance, which contains a (*jointly pre-trained*) pair of watermark and classifier.

```python

import torch
from scripts import raw, tools

# Setup device, can be cpu or cuda
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

RAW = raw.RAWatermark(device = device, wm_index = 0)
```
Then, we can adjust the strength of the watermark by setting the `spa_intensity` and `freq_intensity` parameters before calling the encode method. The `spa_intensity` and `freq_intensity` control the strength of the spatial and frequency domain watermark, respectively. More technical details can be in our paper.

```python

RAW.spa_intensity = 0.1
RAW.freq_intensity = 0.1
```

## 2. Watermark images

In this section, we demonstrate how to watermark images.

First, we initialize the RAWatermark instance, which contains a (*jointly pre-trained*) pair of watermark and classifier.

```python

import torch
from scripts import raw, tools

# Setup device, can be cpu or cuda
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

RAW = raw.RAWatermark(device = device, wm_index = 0)
```

Then, we can watermark an image by calling the `encode_img` method, and detect the watermark by calling the `detect_img` method.

```python

watermarked_img = RAW.encode_img('your_img.png')
RAW.detect_img(watermarked_img, decision_thres=0.5)
```

## 3. Obtain a provable guarantee on the false-positive rate of the image watermark detection

In this section, we demonstrate how to obtain a provable guarantee on the false-positive rate of the image watermark detection.

The main technique behind this guarantee is the use of the *conformal* technique. To be more specific, suppose that we have a set of images to be watermarked, and we want to obtain a provable guarantee on the false-positive rate of the watermark detection for future images. We first calculate the empirical cumulative distribution function (ECDF) of the scores of the watermarked images in the set as follows:

```python   
from statsmodels.distributions.empirical_distribution import ECDF

score = []
for img in your_image_set_to_be_watermarked:
    wm_img = RAW.encode_img(img)
    scores.append(RAW.detect_img(wm_img, prob=True))

ECDF_for_watermarked_images = ECDF(scores)
```

Then, given a pre-specified FPR, we search for a threshold such that the false-positive rate of the watermark detection is at most the FPR, assuming that the future test data is IID with the previously watermarked data (check the details in the paper). The following code snippet demonstrates how to find such a threshold:

```python
def quantile_finder(ecdf, fpr, delta, vali_size):
    range_search = np.linspace(0,1,4000)
    value_to_find = 1 - q + np.sqrt(np.log(2/delta)/ (2 * vali_size))
    if value_to_find > 1:
        return 'no such threshold exists'
    return range_search[np.argmin(np.abs(ecdf(range_search) - value_to_find))]

fpr = 0.1    
threshold = quantile_finder(ECDF_for_watermarked_images, fpr, delta, vali_size)
```
- `delta` is the probability that the resulting by fpr by using the above threshold is larger than fpr. 
- `vali_size` is the size of the `your_image_set_to_be_watermarked` used to calculate the ECDF. 

Finally, we can use the threshold to detect the watermark in future images.
```python
for img in your_Test_image_set:
    RAW.detect_img(wm_img, decision_thres=threshold)
```