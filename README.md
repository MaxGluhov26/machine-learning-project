# Predicting Airline Passenger Satisfaction

**Which passengers are happy, why, and can we tell in advance? A survey of 9,000 flyers, a few models, and a lot of tuning for F1.**

*A Machine Learning course project · Ben-Gurion University of the Negev · 2026 · team of four*

![Final model: validation confusion matrix and ROC curves](images/final_model_evaluation.png)

---

## The short version

We worked on this as a team of four. We got a survey of airline passengers, 9,000 labelled and 1,000 unlabelled, and the question was simple: who is satisfied, why, and can a model predict it for new passengers.

The answer that came out of it: who the passenger is matters most (why they fly and whether they are a loyal customer), followed by the digital experience (in-flight Wi-Fi and online booking). Cleanliness and crew service come next. Delays only hurt once they go past about 15 minutes.

| | |
|---|---|
| **Tools** | Python (pandas, NumPy, scikit-learn, SciPy, seaborn, matplotlib, openpyxl) · Jupyter |
| **Skills** | Exploratory analysis · hypothesis testing (Mann-Whitney, chi-square, Cramér's V) · data cleaning and imputation · scikit-learn pipelines · cross-validation and hyper-parameter tuning · soft-voting ensembles · clustering (K-Means vs. Gaussian Mixture) · decision-threshold tuning for F1 |

## How the final model did

Held-out validation set (1,800 passengers that no model saw during tuning):

| Model | Accuracy | F1 (satisfied) | ROC-AUC |
|---|---:|---:|---:|
| Naive Bayes (Gaussian) | 0.834 | 0.809 | 0.891 |
| Decision tree (tuned) | 0.884 | 0.864 | 0.944 |
| Neural network, MLP (tuned) | 0.896 | 0.879 | 0.961 |
| **Final: soft vote of tree + MLP, threshold 0.48** | **0.898** | **0.883** | **0.963** |

> **A note on the numbers.** These are validation scores from our own split, not the score on the hidden test set. The gap between the ensemble and the best single model is about half a point, which is within the noise of a 1,800-passenger set. The ensemble is more stable, but it isn't a big jump.

## What I'd take away from it

1. **Target the segment, not the average passenger.** Loyal business travellers are about 70% satisfied. Personal travellers are about 10% satisfied, even when their service ratings look similar.
2. **Fix the digital experience first.** In-flight Wi-Fi and online booking are the strongest service ratings in the model. Strong cabin and crew service can partly make up for weak digital service.
3. **Don't over-read the delays.** A delay of up to 15 minutes makes no visible difference. Longer delays cut the share of satisfied passengers from about 46% to about 36%.
4. **Be careful about the sample.** Business travellers are about 3.5 times over-represented against a public benchmark, and business class about 10 times. The relationships should transfer. The satisfaction rate itself shouldn't be read as an airline-wide figure.

## The passenger segments

K-Means with six clusters splits the passengers into groups that differ a lot in how satisfied they are, from 11% to 87%:

| Segment | Who they are | Share | Satisfied |
|---|---|---:|---:|
| All-round happy | Loyal business travellers, mostly in business class, rate everything high | 20% | 87% |
| Happy despite weak digital | Loyal business travellers, rate Wi-Fi and booking low, but seat and crew high | 18% | 85% |
| Long-delay passengers | A small group with an average departure delay of about 3 hours | 3% | 38% |
| Disloyal business travellers | Youngest group, shortest flights | 17% | 22% |
| Weak crew service | Loyal, mostly business travellers, but in-flight service rated 2.3 out of 5 | 18% | 21% |
| Leisure travellers | Loyal personal travellers, almost all in economy, short flights | 25% | 11% |

The clusters are soft, with a silhouette score around 0.09. That's normal for survey data on a 0 to 5 scale, so I treat them as a way to describe the passengers, not as hard boundaries.

## How it fits together

```
Survey data (9,000 labelled, 1,000 unlabelled)
        │
        ▼
Data-quality review  ──►  cleaning and imputation  ──►  feature engineering
(logical errors, outliers,     (fixed typos, imputed      (ordinal class rank,
 sampling bias check)           missing values)            binned groups)
        │
        ▼
Models, each tuned for F1 with 5-fold CV
  decision tree · MLP · Gaussian / multinomial NB · K-Means · GMM
        │
        ▼
Soft-voting ensemble (tree + MLP), threshold chosen on out-of-fold predictions
        │
        ▼
Predictions for the 1,000 hidden passengers  →  outputs/test_predictions.xlsx
```

Preparation runs inside each model's pipeline, so it is refitted on the training folds during cross-validation. That keeps the validation set clean.

## Repo map

| Folder / file | What's inside |
|---|---|
| `notebooks/airline_passenger_satisfaction.ipynb` | The full analysis, end to end: exploration, data quality, preparation, models, clustering, final model and predictions |
| `reports/report.pdf` | The written report with the reasoning, tables and figures |
| `data/Xy_train.csv` | 9,000 labelled passengers (satisfaction is the target) |
| `data/X_test.csv` | 1,000 unlabelled passengers to predict |
| `outputs/test_predictions.xlsx` | The final predictions for the 1,000 passengers |
| `images/` | Figures used in this README |
| `requirements.txt` | Python packages needed to run the notebook |

## Run it yourself

```bash
pip install -r requirements.txt
jupyter notebook notebooks/airline_passenger_satisfaction.ipynb
```

Run all cells from the notebook's folder. It reads the data from `../data` and writes predictions to `../outputs`. The whole notebook runs in about two minutes.
