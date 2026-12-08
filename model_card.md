# Model Card

## Model Details

This project uses a scikit-learn random forest classifier with
`random_state=42` to predict whether a census record falls in the
`<=50K` or `>50K` income category. The model and one-hot encoder are
saved as separate artifacts so the API can apply the same preprocessing
at inference time.

## Intended Use

The model supports an educational demonstration of classification, slice
evaluation, and API deployment. It should be used with example records for
learning and testing. It should be excluded from employment, lending,
benefits, and other decisions about people.

## Training Data

The starter repository provides 32,561 records in `data/census.csv`.
The pipeline trains on 26,048 records from a stratified 80/20 split, which
preserves the approximate income-class proportions in each partition.
Categorical features are one-hot encoded using the training partition.
The pipeline retains the `?` markers in workclass, occupation, and native
country as categories.

## Evaluation Data

The held-out partition contains 6,513 records from the same dataset.
The pipeline uses the fitted training encoder and label binarizer to
process this partition. The slice report in `slice_output.txt` gives
the record count, precision, recall, and F1 for each observed value
of the eight categorical features.

## Metrics

The following results come from the held-out evaluation run on the Mac.
The positive class is `>50K`.

| Metric | Result | Interpretation |
| --- | ---: | --- |
| Precision | 73.27% | Of the records predicted to be above $50,000, 73.27% actually were. |
| Recall | 63.97% | The model identified 63.97% of the records actually above $50,000. |
| F1 | 68.30% | F1 is the harmonic mean of precision and recall. |

## Ethical Considerations

The feature set includes race, sex, and native country. Predictions may
reflect historical disparities in the data, including differences by
demographic group. The overall metrics do not establish equitable
performance across groups.

## Caveats and Recommendations

The evaluation measures performance on one held-out split of the same
dataset. Performance on newer data or other populations is unknown.
Review slice sizes alongside their scores because a few records can
substantially change a small group's results. The current scoring helper
returns 1 for an undefined metric when its denominator is zero, so
perfect slice scores require checking the number of actual and predicted
positive examples before interpretation.
