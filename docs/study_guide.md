# Study guide

## Phase 1: Why explain, and what exactly are we explaining?

### 1.1 Core ideas

**Why Explainable AI (XAI) matters.** A model says a customer has a 69% chance of leaving. A retention agent needs to know what to talk about, a manager needs to know the model isn't relying on something silly, and you need to debug it. A score alone serves none of them.

**Interpretable vs black-box models.** An interpretable model can be read directly. Logistic regression is one weighted sum. Our XGBoost model adds up 400 small trees: every step is visible, but no person can hold them all in mind. "Black box" means *too complex to follow*, not *secret*.

**Transparency and trust.** Transparency means you can inspect how a model works. Trust should come from evidence (held-out performance, calibration, stability, fairness checks), not from a persuasive chart. A clear explanation of a bad model is still an explanation of a bad model.

**Global vs local.**
- Global: "Across all customers, what does the model rely on?"
- Local: "Why did *this* customer get 69%?"

The two can disagree. Contract type may matter a lot overall and barely matter for one particular customer.

**Importance vs contribution.**

| | Feature importance | Feature contribution |
|---|---|---|
| Scope | Whole dataset | One prediction |
| Sign | Usually none | Positive or negative |
| Example | "Tenure is the most used feature" | "Tenure = 2 raised this score" |

**Where it is used.**
- Banking: telling an applicant the main reasons a loan was declined.
- Healthcare: letting a clinician check whether a risk score rests on medically sensible signals.
- Business: choosing which churn drivers are worth testing in a retention experiment.

**Limits of explanations.** They describe the *model*, not the world.
- They are not causal. "Month-to-month raised the score" does not mean switching the contract would keep the customer.
- Correlated features share credit in somewhat arbitrary ways (real example in 1.5).
- Results depend on choices such as background data, sampling and output scale.

### 1.2 The stage in eight steps

**1. Concept.** An explainer takes a prediction function and an input. If the function it sees differs from the one that made the prediction, the explanation is wrong, and nothing crashes to tell you. Phase 1 pins that function down.

**2. Mathematical foundation.** See 1.3.

**3. Why it is required.** SHAP's fast explainers work on the *encoded* matrix (46 columns), while people think in *raw* columns (19). Names, order and encoding must line up between them.

**4. Implementation.**

| File | Job |
|---|---|
| `src/preprocessing.py` | Load, split, build the pipeline, expose the encoded matrix |
| `src/train.py` | Train three models, or check and reuse Project 1's |
| `src/predict.py` | Validate one customer, then score |
| `tests/test_model.py` | Prove the assumptions above |

**5. Important code.**
- `encode(pipeline, X)` returns exactly what the model sees, with column names. A test proves `model(encode(X)) == pipeline(X)`. Every SHAP value later depends on that.
- `load_project1(...)` refits our preprocessing on our training rows and requires the same matrix from Project 1's pipeline. A different training split would give different scaler means, so this also guards against our test rows having been in its training data.
- `validate_customer(...)` is needed because `OneHotEncoder(handle_unknown="ignore")` turns the typo "Fibre optic" into all zeros. You would get a confident score for a customer with no internet type at all.
- `choose_threshold(...)` uses out-of-fold training predictions. Tuning it on test data would be leakage.

**6. Reading the output.** In `reports/metrics.json`, compare `mean_predicted` with `test_churn_rate` (0.265). XGBoost gives 0.266 and Logistic Regression 0.268, so on average they are about right. Random Forest gives 0.394, so its output is a risk *score*, not a probability. See 1.4.

**7. Expected results.** XGBoost: test ROC-AUC 0.847, average precision 0.666, threshold 0.341. Training from scratch and reusing Project 1 give the same metrics. The three models score closely, so Logistic Regression is a serious alternative when readability matters most.

**8. Common mistakes.**
- Fitting the scaler or encoder before splitting the data.
- Explaining column 0 of `predict_proba` (stay) instead of column 1 (churn). Every sign flips.
- Treating class-weighted scores as real probabilities.
- Choosing the model or threshold by test score.
- Reading a regression coefficient alone when features are correlated.

### 1.3 The maths you need before SHAP: odds and log-odds

Logistic regression is linear in **log-odds**, not in probability:

    z = b0 + b1*x1 + ... + bk*xk        p = 1 / (1 + e^(-z))        z = ln(p / (1 - p))

XGBoost also adds its trees together in log-odds. This is why Phase 2's SHAP values for both models will be in log-odds.

**Solved example, from our fitted model.** Take the example customer and change only the contract:

| Contract | Coefficient | Predicted probability |
|---|---|---|
| Month-to-month | +0.573 | 0.671 |
| Two year | -0.758 | 0.350 |

1. Change in log-odds: -0.758 - 0.573 = **-1.331**
2. Odds ratio: e^(-1.331) = **0.264**
3. Starting odds: 0.671 / 0.329 = 2.04
4. New odds: 2.04 x 0.264 = 0.539
5. New probability: 0.539 / 1.539 = **0.350**, which matches the table.

The same -1.331 gives a different probability change for a different starting customer. Log-odds effects add up; probability effects do not. This is also a change in the *model's score*, not a promise about what a real customer would do.

**Standardised features.** Numeric columns are scaled with z = (x - mean) / sd. The tenure coefficient is -1.248 per standard deviation, and one sd is 24.6 months. So, holding other inputs fixed, 24.6 more months multiplies the odds by e^(-1.248) = 0.287.

**Brier score.** The mean of (p - y)^2. Predicting 0.8 for a churner costs 0.04; predicting 0.8 for someone who stays costs 0.64. Unlike ROC-AUC, it penalises badly calibrated probabilities as well as bad ranking.

### 1.4 Why Random Forest says 0.39 when the truth is 0.27

`class_weight="balanced"` makes each churner count as much as 2.77 non-churners (4,139 / 1,495 in training). That multiplies the odds by about 2.77:

    base rate 0.265 -> odds 0.361 -> x 2.77 = 1.00 -> probability 0.50

The forest therefore starts from about 0.50, not 0.265. SHAP confirms it: the Random Forest's expected value is 0.499. Ranking is barely affected, so ROC-AUC still looks healthy. ROC-AUC alone would hide the problem.

### 1.5 Three traps in this dataset

**A coefficient with a surprising sign.** Customers with higher monthly charges churn more, yet the `MonthlyCharges` coefficient is **-0.659**. Fiber optic (+0.654) and the service columns already carry most of that signal, so the coefficient describes what is left *after* holding them fixed. "Higher bills reduce churn" would be a false business claim.

**Seven columns for one fact.** "No internet service" appears in seven encoded columns that are always equal. The model gives each of them -0.275. Any one looks minor; together they are 7 x -0.275 = -1.93, larger than the tenure coefficient.

**Nearly duplicate numbers.** `TotalCharges` and `tenure x MonthlyCharges` correlate at 0.9996. Changing tenure in a what-if analysis while leaving TotalCharges alone creates an impossible customer, so Phase 4 will update both. `num_services` is likewise computed from the service columns.

### 1.6 Link to GATE DA

| Topic | Where it appears here |
|---|---|
| Probability | Odds, conditional probability P(churn given x), effect of class weights |
| Statistics | Standardisation, sampling, stratification, correlation, cross-validation |
| Linear algebra | The weighted sum w.x; one-hot columns that sum to 1 make the matrix rank-deficient |
| Optimisation | Logistic loss with an L2 penalty, which is why duplicate columns get equal weights |
| Machine learning | Bias and variance, ensembles, precision, recall and ROC |

### 1.7 Check yourself

Try each before opening the answer.

<details><summary>1. A customer has p = 0.20. A feature adds +1.0 in log-odds. What is the new p?</summary>

Odds 0.25 x e = 0.680, so p = 0.680 / 1.680 = **0.405**.
</details>

<details><summary>2. Why does an L2 penalty give seven identical columns equal weights?</summary>

Only their sum w affects predictions. The penalty is the sum of squares, which for a fixed total is smallest when the total is split evenly: 7 x (w/7)^2 = w^2/7, against w^2 for putting it all on one column.
</details>

<details><summary>3. ROC-AUC is unchanged if you replace p with p^2. Why? Does the Brier score change?</summary>

Squaring keeps the order of values between 0 and 1, and ROC-AUC depends only on order. The Brier score uses the values themselves, so it generally changes.
</details>

<details><summary>4. Why must the test set be held out from the scaler as well as from the model?</summary>

The scaler's mean and sd are learned. Including test rows lets information about them into training, so the test score no longer measures performance on unseen data.
</details>

**Exercise.** In a Python shell, score `EXAMPLE_CUSTOMER` with `InternetService` set to `"Fibre optic"` by calling the pipeline directly, then through `predict_customer`. Explain the difference.
