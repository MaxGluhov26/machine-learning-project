# Predicting Airline Passenger Satisfaction

Knowing who is flying, and why, tells you more about whether they'll leave happy than how they rated the flight.

![Share of satisfied passengers by average service rating, for business and personal travellers](images/who_vs_ratings.png)

This was my Machine Learning course project at Ben-Gurion University (2026). We were a team of four, and I built almost everything. The data is an airline satisfaction survey supplied for the course: 9,000 passengers with a known answer and 1,000 to predict. It combines 0 to 5 service ratings with flight details and a passenger profile.

## What I found

**Who's flying comes first.** I grouped passengers by the average rating they gave the flight. Even in the top quarter, only 16% of personal travellers were satisfied, against 96% of loyal business travellers. So I wouldn't judge an airline's service by one overall satisfaction number. I'd look at each segment separately.

**Wi-Fi is the service to look at first.** In the final model, in-flight Wi-Fi matters more than any other service rating, about twice as much as cleanliness, which comes next. I'd trial a Wi-Fi upgrade on a few routes and see if satisfaction moves, because a survey can show a link but can't prove the cause.

**Disloyal business travellers aren't a lost cause.** Only 11% of them are satisfied when their ratings are in the lowest quarter, but 53% are when their ratings are in the highest. Better service is worth testing on this group.

## Six kinds of passenger

I also clustered the passengers without telling the algorithm who was satisfied. The six groups it found range from 11% to 87% satisfied.

![Six passenger segments and the share of each that is satisfied](images/passenger_segments.png)

The groups blur into each other (silhouette score about 0.09), so read them as a way to describe passengers, not as hard categories.

## How well it predicts

The final model averages a decision tree and a small neural network. On 1,800 passengers held out from training:

| | Final model | Always guessing one answer |
|---|---:|---:|
| Accuracy (share predicted correctly) | 0.898 | 0.563 at best |
| F1 for "satisfied" (balances misses and false alarms) | 0.883 | 0.608 at best |
| ROC-AUC (how well it ranks passengers; 0.5 is chance) | 0.963 | 0.5 |

These are validation scores from my own split, not scores on the 1,000 unlabelled passengers. Data cleaning and imputation are fitted inside each cross-validation fold, and I chose the model combination and the 0.48 cut-off on out-of-fold predictions. I also repeated 5-fold cross-validation five times on the training data: the average beat the neural network alone in 24 of 25 folds, by about 1.3 points of F1. That's a small but consistent gain.

The data needed work first: 30% of leg-room ratings were missing, one rating was 999 on a 0 to 5 scale, and someone had typed a complaint about their desk job into the travel class field.

**Tools:** Python, pandas, scikit-learn, SciPy, seaborn, Jupyter. **Methods:** hypothesis testing, imputation pipelines, cross-validated tuning, soft-voting ensemble, K-Means and Gaussian mixtures, permutation importance.

## Look around

| Where | What's there |
|---|---|
| [Notebook](notebooks/airline_passenger_satisfaction.ipynb) | The whole analysis, from exploration to predictions |
| [Report](reports/report.pdf) | The written version, with figures (built from [`report.md`](reports/report.md)) |
| [`data/`](data) | The labelled and unlabelled passengers |
| [`outputs/`](outputs) | Predictions for the 1,000 passengers |
| [`original_submission/`](original_submission) | What we handed in for the course (reports in Hebrew) |

To run it (I used Python 3.13):

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook airline_passenger_satisfaction.ipynb
```
