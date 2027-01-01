# Predicting Airline Passenger Satisfaction

Knowing who is flying, and why, tells you more about whether they'll leave happy than how they rated the flight.

![Share of satisfied passengers by average service rating, for business and personal travellers](images/who_vs_ratings.png)

This was my Machine Learning course project at Ben-Gurion University (2026). We were a team of four, and I built almost everything. The data is an airline satisfaction survey supplied for the course: 9,000 passengers with a known answer and 1,000 to predict. It combines 0 to 5 service ratings with flight details and a passenger profile.

**Two versions, two sets of numbers.** We submitted a version tuned for accuracy ([originals](original_submission), in Hebrew). Afterwards it was revised in English: tuned for F1, which the test set was graded on, with better data preparation. The numbers below are from the revised version unless marked *submitted*. The chart above is one of the analyses added after the course.

**Jump to:** [What I found](#what-i-found) · [Every model](#every-model-i-trained) · [Which one won](#which-one-won-and-why) · [How I got there](#how-i-got-there) · [Full walkthrough](reports/report.md)

## What I found

**Who's flying comes first.** I grouped passengers by the average rating they gave the flight. Even in the top quarter, only 16% of personal travellers were satisfied, against 96% of loyal business travellers. So I wouldn't judge an airline's service by one overall satisfaction number. I'd look at each segment separately.

**Wi-Fi is the service to look at first.** In the final model, in-flight Wi-Fi matters more than any other service rating, about twice as much as cleanliness, which comes next. I'd trial a Wi-Fi upgrade on a few routes and see if satisfaction moves, because a survey can show a link but can't prove the cause.

**Disloyal business travellers aren't a lost cause.** Only 11% of them are satisfied when their ratings are in the lowest quarter, but 53% are when their ratings are in the highest. Better service is worth testing on this group.

## Every model I trained

Predicting satisfaction on passengers held out from training. The submitted and revised versions used different splits, so compare within a column, not across.

| Model | What happened | Accuracy, *submitted* | Accuracy, revised | F1, revised |
|---|---|---:|---:|---:|
| Decision tree, fully grown | Memorised the training data (100%), then slipped on new passengers | 0.849 | 0.847 | 0.825 |
| Decision tree, tuned | Grid of 192 settings; depth 7 was enough | 0.883 | 0.884 | 0.864 |
| Neural network, default | Overfitted and hadn't finished training at its limit | 0.885 | 0.888 | 0.871 |
| Neural network, tuned | Two layers (128, 64), picked from 25 random candidates | 0.884 | 0.896 | 0.879 |
| Gaussian naive Bayes | Fast baseline; its independence assumption doesn't hold | 0.826 | 0.834 | 0.809 |
| Multinomial naive Bayes | Weakest; 0-to-5 ratings aren't counts | 0.759 | 0.704 | 0.635 |
| **Tree + network, averaged** | **The final model** | **0.903** | **0.898** | **0.883** |

I also tried different network widths (4 to 128 neurons) and depths (1 to 5 layers). More didn't help.

## Which one won, and why

**The final model averages the tuned decision tree and the tuned neural network**, and calls a passenger satisfied when the combined probability reaches 0.48.

- **It scored best where the choice was made.** On out-of-fold training predictions it reached F1 0.892, against 0.876 for the network and 0.873 for the tree.
- **The two models make different mistakes.** They disagree on 9% of passengers, and averaging settles many of those.
- **Adding naive Bayes made it worse.** It was right on only 49% of the disputed passengers.
- **The gain is real but small.** In 5-fold cross-validation repeated five times (an added check), the average beat the network in 24 of 25 folds, by about 1.3 points of F1.

The submitted version reached the same pair, averaged at a 0.5 cut-off, and scored F1 0.882 on the 1,000 hidden passengers.

On the revised validation set of 1,800 passengers:

| | Final model | Always guessing one answer |
|---|---:|---:|
| Accuracy (share predicted correctly) | 0.898 | 0.563 at best |
| F1 for "satisfied" (balances misses and false alarms) | 0.883 | 0.608 at best |
| ROC-AUC (how well it ranks passengers; 0.5 is chance) | 0.963 | 0.5 |

## Six kinds of passenger

I also clustered the passengers without telling the algorithm who was satisfied. The six groups range from 11% to 87% satisfied.

![Six passenger segments and the share of each that is satisfied](images/passenger_segments.png)

| Clustering step | *Submitted* | Revised |
|---|---|---|
| K-Means with 2 clusters, agreement with real satisfaction | 72.5% | 80.5% |
| Number of clusters chosen (K = 2 to 9 tested) | 5 | 6 |
| Gaussian mixture vs. K-Means, silhouette (higher is better) | 0.022 vs 0.083 | 0.021 vs 0.091 |
| Gaussian mixture vs. K-Means, Davies-Bouldin (lower is better) | 4.53 vs 2.41 | 6.74 vs 2.41 |

K-Means won both times. The groups still blur into each other, so read them as a way to describe passengers, not as hard categories.

## How I got there

**1. Explore.** I looked at every variable's distribution and tested four hunches. Seat comfort, in-flight service and class all go with satisfaction. Delays matter only past about 15 minutes. The number of colours on the plane, as expected, doesn't. The sample also has far more business travellers than an industry benchmark, so its satisfaction rate isn't an airline-wide figure.

![Seat comfort, in-flight service, delay and class against satisfaction](images/hypotheses.png)

**2. Clean.** 30% of leg-room ratings were missing, one rating was 999 on a 0 to 5 scale, two ages were over 150, and someone had typed a complaint about their desk job into the travel class field. I dropped two nearly empty rows and filled in the rest.

**3. Build features.** Class became an ordered number, and age, distance and delay were grouped into bands. All of it is fitted on training folds only.

**4. Tune.** For the tree, depth mattered far more than anything else. For the network, bigger mostly meant more memorising.

![Decision tree tuning: each setting against cross-validation score](images/tree_grid.png)
![Network width and depth against training and validation score](images/sweeps.png)

**5. Explain.** Type of travel, Wi-Fi, customer type and cleanliness drive the final model's predictions.

![What the final model relies on](images/final_model_importance.png)

The [full walkthrough](reports/report.md) ([PDF](reports/report.pdf)) has every step, table and chart, including the data dictionary, the tree diagrams, one passenger traced through the tree and the confusion matrices.

**Tools:** Python, pandas, scikit-learn, SciPy, seaborn, Jupyter. **Methods:** hypothesis testing, imputation pipelines, cross-validated tuning, soft-voting ensemble, K-Means and Gaussian mixtures, permutation importance.

## Look around

| Where | What's there |
|---|---|
| [Notebook](notebooks/airline_passenger_satisfaction.ipynb) | The whole analysis, from exploration to predictions |
| [Walkthrough](reports/report.md) | The written version with every chart, also as [PDF](reports/report.pdf) |
| [`data/`](data) | The labelled and unlabelled passengers |
| [`outputs/`](outputs) | Predictions for the 1,000 passengers |
| [`original_submission/`](original_submission) | What we handed in for the course (reports in Hebrew) |

To run it (I used Python 3.13):

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook airline_passenger_satisfaction.ipynb
```
