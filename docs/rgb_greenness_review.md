# RGB greenness review

This optional review flags bright wood-score candidates with green RGB evidence. It leaves the probability raster unchanged. The flags can include real wood, grass and other vegetation. They cannot identify tree crowns with certainty.

~~~powershell
python scripts/assess_rgb_greenness.py --probability wood_probability.tif --rgb rgb.tif --classification classification.json --labels pseudo_labels.tif --output green_review
~~~

The RGB bands must be red, green and blue in that order and share the probability grid. The classification report supplies the per-site binary score split. The optional pseudo-label raster uses 0 for background, 1 for wood and 255 for unlabelled.

The review computes GLI as (2G−R−B)/(2G+R+B), NGRDI as (G−R)/(G+R), and normalized ExG as (2G−R−B)/(R+G+B). The input values are RGB digital numbers. Brightness is the sum of the three channels. The bright cutoff is the 90th percentile of valid pixels at each site.

The direct flag requires a score at or above the binary split, brightness at or above the cutoff, and both GLI and NGRDI at least 0.05. The context flag uses the same score and brightness rules and requires at least half of valid pixels in a square neighborhood of approximately 0.35 m radius to meet both greenness rules. These thresholds are exploratory choices.

The flag raster uses 0 for no flag, 1 for direct only, 2 for context only, 3 for both and 255 for no-data. Reports compare flags with the available pseudo-labels where they overlap the score raster. Those labels were used in training and cannot establish accuracy. An example tile is selected for its number of context flags.

Bright white pixels can have little greenness even on a tree crown. Neighborhood evidence can help identify some such pixels, although logs beside foliage can also be flagged. Review independent crown and wood annotations before applying any suppression.

Formula reference [RGB Visible Indices for Image Analysis](https://cran.csail.mit.edu/web/packages/rgbIndices/vignettes/rgbIndices.html) and [RGB index examples](https://www.frontiersin.org/journals/environmental-science/articles/10.3389/fenvs.2024.1439045/full). NGRDI and ExG normalization conventions vary across implementations. The formulas above define this implementation.
