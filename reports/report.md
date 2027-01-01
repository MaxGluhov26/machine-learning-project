# Predicting Airline Passenger Satisfaction

<p class="meta">Machine Learning course project · Ben-Gurion University of the Negev · 2026<br>
Team of four, including Max Gluhov<br>
Code: <code>airline_passenger_satisfaction.ipynb</code> (runs end to end in about two minutes)</p>

This is the full walkthrough of the project, in English. The course submission (parts A and B, in Hebrew, tuned for accuracy) is in [`original_submission/`](../original_submission). **The work below is a revised version made after the course**: tuned for F1, with different data preparation and a new split, so its numbers differ from the submitted ones. [Section 7](#7-what-was-submitted-and-what-changed) puts the two side by side.

> **Summary.** From a survey of 9,000 airline passengers we built a classifier that predicts whether a passenger is *satisfied* or *neutral / dissatisfied*. After a data-quality review we compared decision trees, neural networks and naive Bayes, and used clustering to describe passenger segments, tuning the classifiers for F1, the metric used to score the hidden test set. The final model, a soft-voting ensemble of a tuned decision tree and a tuned neural network, reaches **accuracy 0.898, F1 0.883 and ROC-AUC 0.963** on validation data. Satisfaction depends most on **who the passenger is** (purpose of travel and loyalty), then on **in-flight Wi-Fi** and cleanliness. Clustering finds six passenger segments whose satisfaction ranges from 11% to 87%.

## 1. Problem and data

Satisfaction drives loyalty and word of mouth, and therefore an airline's competitiveness. Earlier studies explain it with quantitative surveys comparing low-cost and full-service airlines (Kos Koklic et al., 2017), statistical models linking personality, trust and service quality to satisfaction and loyalty (Leon & Dixon, 2023) and text mining of passenger reviews (Sezgen et al., 2019). **Research question:** which passenger, flight and service attributes influence satisfaction, and can they predict the binary target `satisfaction` for new passengers?

The data is an airline passenger satisfaction survey supplied for the course: 9,000 labelled passengers (training) and 1,000 unlabelled passengers (test). It mixes **survey ratings** on a 0 to 5 scale (Wi-Fi, online booking, seat comfort, cleanliness, crew service and others), **operational data** (flight distance, departure and arrival delay) and **profile data** (gender, age, customer type, type of travel, class, which is ordinal: Eco < Eco Plus < Business). We do not have full information on where the data was collected, the target population or the sampling method. One column, `Plane colors`, has no plausible link to the experience.

| Variable | Meaning | Type |
|---|---|---|
| `satisfaction` | Satisfied, or neutral / dissatisfied (the target) | Binary |
| `Gender` | Female or male | Binary |
| `Customer Type` | Loyal or disloyal customer | Binary |
| `Age` | Passenger age in years | Continuous |
| `Type of Travel` | Business or personal trip | Binary |
| `Class` | Eco, Eco Plus, Business (or Unknown) | Ordinal |
| `Flight Distance` | Length of the flight | Continuous |
| `Plane colors` | Number of colours on the aircraft | Discrete |
| `Inflight wifi service` | Rating, 0 to 5 | Ordinal |
| `Departure/Arrival time convenient` | Rating, 0 to 5 | Ordinal |
| `Ease of Online booking` | Rating, 0 to 5 | Ordinal |
| `Gate location` | Rating | Ordinal |
| `Food and drink` | Rating, 0 to 5 | Ordinal |
| `Seat comfort` | Rating | Ordinal |
| `On-board service` | Rating | Ordinal |
| `Leg room service` | Rating, 0 to 5 | Ordinal |
| `Baggage handling` | Rating | Ordinal |
| `Checkin service` | Rating | Ordinal |
| `Inflight service` | Rating, 0 to 5 | Ordinal |
| `Cleanliness` | Rating | Ordinal |
| `Departure Delay in Minutes` | Delay at departure | Continuous |
| `Arrival Delay in Minutes` | Delay at arrival | Continuous |

### Prior probabilities

![Share of each class of the target.](../images/target.png)

The target is reasonably balanced (56.4% neutral / dissatisfied, 43.6% satisfied). Continuous variables are right-skewed: over half the flights leave on time, with a delay tail up to about 600 minutes.

![Continuous variables over their full range (delays on a log count axis).](../images/distributions.png)

![Survey ratings, 0 to 5.](../images/ratings.png)

![Gender, customer type, type of travel and class. 82% are loyal customers and 70% travel on business.](../images/categories.png)

### Sampling bias

Balance concerns the target; **sampling bias** concerns the features. We compared the sample with the U.S. *Survey of International Air Travelers* (SIAT; business travel mapped to its business purpose, first class excluded; figures in the appendix):

| Share of passengers | This dataset | SIAT | Ratio |
|---|---:|---:|---:|
| Business travel | 69.6% | 19.8% | 3.5x |
| Business class (known classes) | 41.5% | 3.9% | 10.6x |
| Premium economy, Eco Plus (known classes) | 7.3% | 14.4% | 0.5x |
| Economy (known classes) | 51.3% | 81.7% | 0.6x |

The sample is biased towards business travellers and premium cabins, so satisfaction rates should not be read as airline-wide figures. The relationships between features and satisfaction can still be learned.

### Relationships between features

Most ratings are discrete, so a pair plot is unreadable. We used Spearman correlations for numeric and ordinal pairs and Cramer's V for categorical pairs.

![Spearman correlations between numeric and ordinal features.](../images/correlations.png)

1. Departure vs. arrival delay (Pearson 0.96, Spearman 0.73): near-duplicate information.
2. Type of travel and class (Cramer's V 0.43, the strongest categorical link): 64% of business travellers with a known class fly business class, against 7% of personal travellers. We use this to impute unknown classes.
3. Digital ratings: Wi-Fi and online booking (rho 0.45).
4. Cabin ratings: food, seat comfort and cleanliness (0.24 to 0.43).
5. Crew and handling ratings: in-flight service, on-board service, baggage (0.29 to 0.41).

We expected but did not find relationships between age or flight distance and any rating (|rho| of 0.10 or less), nor between delays and ratings. The correlated groups matter for naive Bayes, which assumes independent features.

### Hypotheses

Each domain hypothesis was tested formally: Mann-Whitney U for ratings and delay, chi-square for categorical variables (5% level).

![Seat comfort, in-flight service, departure delay and class against satisfaction.](../images/hypotheses.png)

| Hypothesis | Evidence | Verdict |
|---|---|---|
| Higher seat comfort, more satisfied | Mean 3.60 vs 3.02, p < 0.001 | Supported |
| Better in-flight service, more satisfied | Mean 3.84 vs 3.33, p < 0.001 | Supported |
| Longer delay, less satisfied | Significant (p < 0.001), but only beyond about 15 minutes: 46% satisfied up to 15 minutes, 36 to 37% for 16 to 180 minutes (the 87 passengers beyond 3 hours are too few to say more) | Supported, small effect |
| Higher class, more satisfied | 68% satisfied in Business vs about 26% in Eco and Eco Plus | Strongly supported |
| Plane colours irrelevant | Same share satisfied for 1, 2, 3 colours; chi-square p = 0.57 | Supported (drop) |

![Satisfaction by number of plane colours: no difference, so the column is dropped.](../images/plane_colors.png)

### Who is flying vs. how they rate the flight (added after the course)

We gave each passenger the mean of their 12 service ratings and split passengers into four equal-sized groups by it. **Who the passenger is matters more than how they rated the flight:** even in the highest-rating group only 16% of personal travellers are satisfied, against 96% of loyal business travellers. Disloyal business travellers do respond to ratings (11% satisfied in the lowest group, 53% in the highest).

![Share satisfied by average service rating and type of passenger.](../images/who_vs_ratings.png)

## 2. Data quality and preparation

Data is scarce, so one bad value should not cost a whole passenger. Invalid values become missing values and are imputed, and only rows with almost no usable information are dropped.

| Issue | Rows | Decision |
|---|---:|---|
| Two corrupted rows missing 10 to 16 values | 2 | Drop: too little left to impute |
| Arrival delay missing | 471 | Drop the column: duplicates departure delay (r = 0.96) |
| Plane colors | all | Drop the column: no association with satisfaction |
| Age 157 and 156 (impossible) | 2 | Set to missing, impute the median |
| Gate location = 999 (scale 1 to 5) | 1 | Set to missing, impute the median |
| Flight distance = -204 | 1 | Fix to 204 (sign typo) |
| Free text in Class | 1 | Treat as missing, impute |
| Class = Unknown | 1,311 | Impute the most common class for the passenger's type of travel and customer type (about 69% correct vs 51% for always guessing Eco) and keep a flag |
| Leg room service missing | 2,701 | Impute the median within the passenger's class |
| Long delays and long flights (IQR outliers) | 1,239 / 205 | Keep: real, rare events |

**Feature engineering.** Class becomes an ordinal rank (Eco 0, Eco Plus 1, Business 2). Age, flight distance and departure delay are also binned into ordered groups. The MLP and the clustering use only the continuous originals.

**Avoiding leakage.** Imputation values, the class lookup and scaling live in a scikit-learn pipeline fitted on training folds only. The labelled data is split 80/20 (stratified); hyper-parameters are chosen by stratified 5-fold cross-validation on the training set, tuning for F1.

## 3. Supervised models

### 3.1 Decision tree

A fully grown tree (685 leaves) reaches F1 = 1.0 on training but only 0.825 on validation: every training passenger is distinct, so it can memorise them all. ![The first three levels of the unpruned tree.](../images/full_tree.png)

We tuned `max_depth` (3 to 20), `min_samples_split` (2 to 20), `min_samples_leaf` (1 to 10) and the criterion (Gini or entropy) with a 192-combination, 5-fold grid search. The best setting is entropy, depth 7, leaf size 10 (CV F1 0.872).

![Best CV F1 on training vs validation folds for each hyper-parameter value.](../images/tree_grid.png)

Depth dominates: validation F1 stops improving after depth 7 while training F1 keeps rising, which is overfitting. The tuned tree reaches validation F1 0.864 (accuracy 0.884), 3.9 points above the unpruned tree.

![First three levels of the tuned tree.](../images/tree.png)

The first split is business vs. personal travel: personal travellers are only about 10% satisfied. Business travellers split on loyalty (loyal 70% satisfied, disloyal 23%), then loyal ones on cleanliness. Wi-Fi is the next split for personal travellers.

![Tree feature importances (top 12).](../images/tree_importance.png)

**Following one passenger.** One validation passenger, traced through the tuned tree: business travel, loyal customer, cleanliness 3, in-flight service 4, baggage handling 4, on-board service 1, Wi-Fi 5. The leaf gives P(satisfied) = 0.67, so the tree predicts *satisfied*, which is correct.

### 3.2 Neural network (MLP)

Inputs are z-scored on training data (not min-max, because delays have extreme outliers). The scikit-learn default (one hidden layer of 100 ReLU units, 200 epochs) did not converge and overfits: training F1 0.944 vs validation 0.871. We fixed the Adam solver, early stopping and a 300-epoch ceiling, and tuned the hidden layer sizes from (32) to (64, 64, 64), the L2 penalty alpha (1e-5 to 1e-1, log scale) and the activation (ReLU or tanh).

![Default network: training loss is still falling at the 200-epoch limit.](../images/mlp_loss.png)

![Width and depth sweeps (single runs).](../images/sweeps.png)

Width brings no systematic gain, and extra depth raises training F1 (0.89 to 0.92) without raising validation F1. A 25-candidate randomised search with 5-fold CV selected two layers (128, 64), tanh and alpha of about 0.06 (CV F1 0.876). Validation F1 rose to 0.879 (accuracy 0.896, AUC 0.961). The top eight candidates are within about half a point of one another, so capacity is not the bottleneck.

The best of the 25 candidates:

| Hidden layers | Activation | alpha | CV train F1 | CV validation F1 |
|---|---|---:|---:|---:|
| (128, 64) | tanh | 0.0587 | 0.903 | 0.876 |
| (128, 64) | tanh | 0.0001 | 0.902 | 0.874 |
| (128, 64) | tanh | 0.0105 | 0.901 | 0.874 |
| (64, 64) | ReLU | 0.0007 | 0.905 | 0.873 |

The selected network has 20 inputs, layers of 128 and 64 neurons, and one output. Early stopping ended training after 57 epochs.

![Tuned network, validation confusion matrix.](../images/mlp_confusion.png)

### 3.3 Naive Bayes

Wi-Fi and online-booking ratings are dependent even within each class (Cramer's V 0.37 to 0.55, p < 0.001), so the independence assumption is violated. Gaussian NB reaches F1 0.809 (accuracy 0.834); multinomial NB on min-max-scaled features is weaker (F1 0.635). Both are useful as fast, transparent baselines.

![Both naive Bayes models, validation confusion matrices.](../images/nb_confusion.png)

**One passenger's probabilities.** For a loyal business traveller with unknown class, Wi-Fi 4 and cleanliness 4, Gaussian NB gives P(satisfied) = 0.742 and P(neutral / dissatisfied) = 0.258. It predicts *satisfied*, and this time it is wrong.

## 4. Clustering: passenger segments

K-Means with K = 2 on the standardised features agrees with the true label for 80.5% of passengers. To choose K we compared K = 2 to 9.

![Two clusters (left) against true satisfaction (right), on two principal components.](../images/kmeans_vs_labels.png)

![K-Means for K = 2 to 9.](../images/k_scatter.png)

![Inertia, Davies-Bouldin index and silhouette score by K.](../images/k_scores.png)

Inertia has no sharp elbow, the Davies-Bouldin index is lowest at K = 6, and silhouette never exceeds 0.11, so segments are soft groupings. We use K = 6.

| Segment | Profile | Share | Satisfied |
|---|---|---:|---:|
| All-round happy | Loyal business travellers, 60% business class, high ratings including Wi-Fi (4.1) | 20% | 87% |
| Happy despite weak digital | Loyal business travellers; Wi-Fi and booking rated 2.0, cabin and crew high | 18% | 85% |
| Long-delay passengers | Average departure delay of 188 minutes | 3% | 38% |
| Disloyal business travellers | Youngest group (34), shortest flights | 17% | 22% |
| Weak crew service | In-flight service 2.3, cleanliness 2.7 | 18% | 21% |
| Leisure travellers | Loyal, personal travel, almost all economy | 25% | 11% |

The first two segments suggest that good cabin and crew service can go a long way to compensate for weak digital service. Two of the three large dissatisfied groups are defined by who flies (leisure and disloyal business travellers); the weak-crew-service segment is the clearest service-driven group.

A Gaussian mixture model scored worse than K-Means on both internal metrics (silhouette 0.021 vs 0.091; Davies-Bouldin 6.74 vs 2.41) and is harder to explain.

![K-Means and the Gaussian mixture at K = 6.](../images/gmm.png)

## 5. Model comparison and final model

| Validation set (n = 1,800) | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| Baseline: always neutral / dissatisfied | 0.563 | – | 0.000 | 0.000 | – |
| Baseline: always satisfied | 0.437 | 0.437 | 1.000 | 0.608 | – |
| Decision tree (unpruned) | 0.847 | 0.825 | 0.826 | 0.825 | 0.845 |
| Decision tree (tuned) | 0.884 | 0.883 | 0.846 | 0.864 | 0.944 |
| MLP (default) | 0.888 | 0.879 | 0.863 | 0.871 | 0.955 |
| MLP (tuned) | 0.896 | 0.889 | 0.869 | 0.879 | 0.961 |
| Gaussian NB | 0.834 | 0.814 | 0.804 | 0.809 | 0.891 |
| Multinomial NB | 0.704 | 0.689 | 0.589 | 0.635 | 0.767 |
| **Final: soft vote DT + MLP, threshold 0.48** | **0.898** | **0.884** | **0.882** | **0.883** | **0.963** |

The decision threshold (0.48, also chosen out-of-fold) moves validation F1 only from 0.880 to 0.883.

![Final model: validation confusion matrix and ROC curves.](../images/final_model.png)

On this single split the ensemble beats the best single model (F1 0.879) by only about 0.4 points. To check that against luck, we scored the tree, the MLP and their soft vote on 25 folds of the training set (5-fold, repeated 5 times, threshold 0.5):

| Model | Mean F1 | Std. dev. | Lowest fold | Highest fold |
|---|---:|---:|---:|---:|
| Decision tree (tuned) | 0.870 | 0.009 | 0.850 | 0.889 |
| MLP (tuned) | 0.878 | 0.009 | 0.862 | 0.896 |
| Soft vote DT + MLP | 0.891 | 0.009 | 0.880 | 0.913 |

The soft vote is ahead of the MLP in 24 of the 25 folds, by 1.3 points of F1 on average: a small but consistent gain. This is a stability check rather than a fresh test, since the folds reuse the data used for tuning.

Permutation importance (the drop in validation F1 when one column is shuffled) shows what the final model relies on:

![Permutation importance of the final model.](../images/final_model_importance.png)

**Test predictions.** The 1,000 test passengers receive the same preparation; no rows are dropped and order is preserved. The ensemble was refitted on all labelled passengers and predicts 43.5% satisfied, in line with the training rate (43.6%).

### Which model was chosen, and why

**The final model is a soft vote of the tuned decision tree and the tuned neural network, calling a passenger satisfied when the averaged probability is at least 0.48.** Every combination was compared on out-of-fold predictions from the training set, so the validation set played no part in the choice:

| Candidate | Out-of-fold accuracy | Out-of-fold F1 |
|---|---:|---:|
| **Soft vote: tree + network** | **0.906** | **0.892** |
| Network alone | 0.894 | 0.876 |
| Hard vote: tree + network + Gaussian NB | 0.891 | 0.873 |
| Tree alone | 0.890 | 0.873 |
| Soft vote: tree + network + Gaussian NB | 0.891 | 0.872 |
| Gaussian NB alone | 0.835 | 0.807 |

The tree and the network disagree on 9.1% of passengers, and averaging their probabilities resolves many of those cases. Adding naive Bayes hurts, because it is right on only 49% of the disputed passengers.

![Out-of-fold F1 by decision threshold.](../images/threshold.png)

## 6. Conclusions and recommendations

1. **Who the passenger is matters most.** Personal travellers (10% satisfied) and disloyal customers (23%) are far less satisfied than loyal business travellers (70%).
2. **In-flight Wi-Fi is the strongest service lever**, followed by cleanliness. Online booking adds much less once Wi-Fi is known.
3. Baggage handling, in-flight service and on-board service matter less.
4. **Delays matter less than expected.** Up to 15 minutes makes no visible difference; longer delays cost about nine points of satisfaction but add little predictive power once ratings are known.

**Recommendations.** Test an in-flight Wi-Fi upgrade on some routes first, since the data shows association and not cause. Target crew training and cleanliness checks where those ratings are low. For leisure travellers, test expectation management and tailored offers, since few are satisfied however they rate the service. Do not write off disloyal business travellers, whose satisfaction rises clearly with their ratings. Use the predicted probability after each flight to flag likely-dissatisfied passengers for follow-up.

**Limitations and next steps.** The sample over-represents business travellers and premium cabins. 14.6% of classes and 30% of leg-room ratings had to be imputed, and the headline scores come from one 80/20 split and seed. Next steps: gradient-boosted trees, SHAP explanations, nested cross-validation and business-cost-based threshold tuning.

## 7. What was submitted, and what changed

The course submission tuned every model for **accuracy**, on 7,195 training and 1,799 validation passengers:

| Submitted model | Train accuracy | Validation accuracy | Validation F1 |
|---|---:|---:|---:|
| Decision tree, fully grown | 1.000 | 0.849 | |
| Decision tree, tuned (entropy, depth 7, leaf 2, split 20) | 0.899 | 0.883 | 0.863 |
| Neural network, default (100) | 0.950 | 0.885 | |
| Neural network, tuned (128, 64; tanh; alpha 8.5e-5) | 0.905 | 0.884 | 0.866 |
| Gaussian naive Bayes | 0.825 | 0.826 | |
| Multinomial naive Bayes | 0.771 | 0.759 | |
| **Final: soft vote of tree and network, threshold 0.5** | | **0.903** | **0.888** |

A weighted score (validation accuracy and F1, minus the train-validation gap) ranked the network first among single models; averaging it with the tree did better still. The submission predicted 441 of the 1,000 test passengers as satisfied and scored F1 0.882 on the hidden labels. Its clustering used K-Means with K = 2 (72.5% agreement with the labels), chose K = 5, and compared it with a Gaussian mixture (silhouette 0.083 vs 0.022; Davies-Bouldin 2.41 vs 4.53).

**What changed afterwards, and why the numbers differ:**

- Models are tuned for F1, the metric the test set was graded on.
- Bad values are imputed instead of dropping their rows, class is ordinal, and preparation is fitted inside each fold. This also changes the split, and with it every score.
- The network search uses 5 folds instead of 3.
- The combination and threshold are chosen on out-of-fold predictions.
- The clustering features changed, and K = 6 now has the best Davies-Bouldin index.
- New analyses: who is flying vs. how they rate, permutation importance and repeated cross-validation.

## References

- U.S. National Travel and Tourism Office, *Survey of International Air Travelers*: <https://www.trade.gov/survey-international-air-travelers-siat>
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825 to 2830.
- Kos Koklic, M., Kukar-Kinney, M., & Vegelj, S. (2017). *Journal of Business Research*, 80, 188 to 196.
- Leon, S., & Dixon, S. (2023). *Journal of Air Transport Management*, 113, 102487.
- Sezgen, E., Mason, K. J., & Mayer, R. (2019). *Journal of Air Transport Management*, 77, 65 to 74.

## Appendix: SIAT benchmark

Figures as recorded in the original course submission, taken from the SIAT dashboard and tables. The submission does not state the calendar quarters.

**Purpose of trip** (all purposes, weighted): business / professional 19.8%, vacation / holiday and visiting friends or relatives 83.1%.

**Class of service**, the last three quarters available at the time:

| Class | 7,762 respondents | 7,856 respondents | 8,342 respondents | Weighted, first class excluded |
|---|---:|---:|---:|---:|
| First | 1.2% | 0.8% | 0.7% | excluded |
| Executive / business | 3.7% | 4.1% | 3.8% | 3.9% |
| Premium economy | 13.9% | 14.8% | 14.1% | 14.4% |
| Economy | 81.2% | 80.3% | 81.4% | 81.7% |
