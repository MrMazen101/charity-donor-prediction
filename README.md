# Charity Donor Prediction

![tests](https://github.com/MrMazen101/charity-donor-prediction/actions/workflows/tests.yml/badge.svg)

Helps a charity decide who to write to. People who earn more than $50,000 a year are the most likely donors, so the
model predicts income from census data and ranks people by it.

![Planning a campaign, then checking one person](docs/demo.gif)

## Results

Tested on 9,045 people the models did not train on:

| Approach | Precision | Recall | F0.5 | Accuracy |
|---|---|---|---|---|
| Contact everyone | 25% | 100% | 0.292 | 24.8% |
| Random forest | 69% | 63% | 0.679 | 83.9% |
| Support vector machine | 72% | 57% | 0.685 | 83.9% |
| AdaBoost | 76% | 57% | 0.712 | 84.9% |
| **AdaBoost, tuned** | **77%** | **61%** | **0.734** | **85.9%** |

F0.5 counts precision more than recall, because every letter to someone who will not donate costs money.

![What the model relies on](docs/feature_importance.png)

The census data also records race and sex. The model does not use them, because a charity should not choose who to
contact that way.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py     # dashboard, uses the saved model
python train.py          # compare the models and tune AdaBoost again
```

## Tests

```bash
pip install pytest
pytest
```

## Credits

The task comes from the Udacity Machine Learning Engineer Nanodegree. The data is the
[Census Income dataset](https://archive.ics.uci.edu/dataset/20/census+income) (UCI), from the 1994 US census.
