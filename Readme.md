# Customer Churn Prediction with Temporal Validation, RFM Segmentation, and Explainable AI (XGBoost + TreeSHAP)

**Project type:** Business Analytics / Data Science capstone  
**Dataset:** UCI Machine Learning Repository — *Online Retail* (UK non-store online retail, December 2010–December 2011)  
**Implementation:** Python pipeline (`scripts/`), modular library (`src/`), interactive dashboard (Streamlit)

---

## 1. Executive summary

This project builds an **audit-ready churn modeling workflow** on transactional retail data. Unlike typical student exercises that split rows at random and report misleading accuracy, the project uses a **fixed observation date** \(T\): all predictive features are computed from **strictly pre-\(T\)** behavior, and the churn label is determined only from **post-\(T\)** purchases. That **temporal firewall** aligns the analysis with how churn would be scored in production (“what we knew yesterday” vs. “what happened tomorrow”).

A **gradient-boosted tree classifier (XGBoost)** predicts whether a customer will fail to purchase during a defined forward window. **Class imbalance** is handled with `scale_pos_weight`. **Model ranking for interventions** uses a business-oriented score: **expected monetary exposure** \(\hat{S}_i = \hat{P}(\text{churn}_i) \times \text{AOV}_i\), not raw probability alone. **Explainability** is delivered with **TreeSHAP**, supporting both global importance and segment-level narratives. A **marketing export** produces an **RFM-style 5×5 Recency × Frequency heatmap** with **per-cell top SHAP drivers**, formatted for presentation tools. A **Streamlit** application ties metrics, charts, and a simple **what-if discount** calculator to a non-technical audience.

**Headline takeaway:** The value of the system is not a single accuracy figure, but **ranking quality under a fixed intervention budget** (Precision@\(K\)), **robustness across thresholds** (PR-AUC), and **interpretable drivers** that marketing can act on.

---

## 2. Business problem and objectives

### 2.1 Problem

Retail and subscription businesses lose revenue when previously active customers **stop purchasing**. Early identification of **at-risk, high-value** customers enables targeted retention (discounts, service outreach, assortment changes). Models that are neither **time-safe** nor **explainable** are difficult to deploy and defend.

### 2.2 Objectives

1. **Define churn** with an explicit time horizon relative to a chosen observation date.  
2. **Engineer customer-level features** from invoices only (no synthetic “failed payment” fields).  
3. **Train a strong tabular classifier** with imbalance-aware settings.  
4. **Evaluate** with metrics appropriate for rare/severe outcomes and **fixed outreach capacity**.  
5. **Explain** predictions with SHAP aligned to real features.  
6. **Support decisions** via a dashboard and **exportable segment tables** (RF× heatmap + drivers).

---

## 3. Data source and preprocessing

### 3.1 Source

- **Repository:** UCI Machine Learning Repository — Online Retail.  
- **Unit of observation (raw):** line items (invoice lines) with `InvoiceNo`, `StockCode`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`, etc.  
- **Time span:** approximately **2010-12-01** through **2011-12-09** (dataset end).

The pipeline can **download** the spreadsheet automatically (with a **zip fallback** if the direct `.xlsx` URL fails) or use a file placed under `data/raw/`.

### 3.2 Cleaning rules (implemented)

Consistent cleaning is critical so monetary and frequency features are not distorted by returns or anonymous baskets.

| Rule | Rationale |
|------|-----------|
| Drop rows with **missing `CustomerID`** | Churn is defined at customer level; anonymous rows cannot be tracked. |
| Keep **`Quantity > 0`** | Removes return-like negative quantities from the modeling base. |
| **`LineTotal = Quantity × UnitPrice`** | Monetary features use net positive line revenue. |
| **De-duplicate** obvious duplicate lines | Reduces double-counting from repeated extractions. |

**Caveat:** Cancellation semantics can be more complex in real ERP data (credit notes, paired invoices). This dataset is handled with the standard UCI cleaning assumptions above.

---

## 4. Temporal design (“temporal firewall”)

### 4.1 Observation point and windows

| Concept | Definition (as implemented) |
|--------|------------------------------|
| **Observation date \(T\)** | **2011-09-01** |
| **Feature lookback** | All valid line items with **invoice calendar day** in **[2010-12-01, \(T\))** (day-normalized; exclusive of \(T\)). |
| **Label window** | Calendar days **2011-09-01** through **2011-11-30** inclusive. |
| **Label observability** | Dataset extends past **2011-11-30**, so for this horizon the “did they return?” outcome is **observable** for customers active before \(T\). |

This design **blocks the most common leakage failure mode**: using any statistic that includes purchases after \(T\) to predict churn defined on post-\(T\) silence.

### 4.2 Eligibility

A customer enters the modeling frame if they have **at least one** valid (cleaned) transaction in the **lookback** window. The label is then:

- **`y_churn = 0`** if the customer has **at least one** transaction on any day in the **label window**.  
- **`y_churn = 1`** otherwise (**no purchase** in that window).

**Interpretation:** This is **silent churn** on a fixed horizon, not “lifetime lapsed” with ambiguous censoring.

### 4.3 Train vs. test split (model holdout)

Features and labels are both **legitimate at \(T\)** for every customer in the snapshot. To estimate generalization, the project uses a **stratified 80/20 split of customers** (same \(T\), same label definition). This split does **not** replace the temporal firewall: it is **not** a random split of transactions across time; it is a **holdout of customers** for scoring quality.

**Reporting discipline:** Metrics computed on the **20% holdout** reflect **model ranking quality** on unseen customers **at the same snapshot**. They are **not** the same as “next quarter’s live A/B test” unless you explicitly roll \(T\) forward in a backtest design.

---

## 5. Customer-level feature engineering

All features below are computed **only from lookback activity** (strictly before \(T\)).

### 5.1 Core behavioral and “RFM-like” quantities

| Feature | Description |
|---------|-------------|
| **`recency_days`** | Days between **\(T\)** (normalized) and the customer’s **last purchase day** in lookback. |
| **`frequency_invoices`** | Count of **distinct `InvoiceNo`** in lookback (order incidence). |
| **`monetary_total`** | Sum of **`LineTotal`** in lookback. |
| **`aov`** | Average order value: `monetary_total / frequency_invoices`. |

### 5.2 Breadth, price posture, momentum, rhythm

| Feature | Description |
|---------|-------------|
| **`sku_breadth`** | Distinct **`StockCode`** count — assortment exploration / variety. |
| **`avg_unit_price`** | Weighted-average unit price posture (premium vs. discount SKU mix proxy). |
| **`monetary_velocity`** | Spend in the **last 30 days** of lookback vs. a **uniform expected** spend over the full lookback (captures **late-window slowdown**). |
| **`mean_gap_filled`** | Mean **inter-order gap** (invoice-level dates); for one-time buyers, filled with a **global median** gap from multi-order customers (used for baseline logic and stability). |
| **`std_gap`** | Variability of inter-order gaps; **one-time buyers** use a **sentinel** value (lookback span) so the model can separate “undefined variability” from true volatility. |
| **`is_one_time_buyer`** | Indicator for **single-invoice** customers in lookback. |

These choices reflect **UCI reality**: explanations must refer to **quantities, invoices, SKUs, prices, and timing** — not hypothetical payment-failure counters.

### 5.3 Competitive baseline (non-ML)

A **recency vs. individual rhythm** heuristic flags high risk when:

\[
\text{recency\_days} > 2 \times \text{clip}(\text{mean\_gap\_filled},\, 14,\, 180)
\]

- **Floor (14 days)** and **cap (180 days)** prevent pathological thresholds for very short or very long inferred cycles.  
- One-time buyers rely on the **filled** mean gap (median fallback), as described above.

This baseline is used for **sanity checking** and as a **benchmark for Precision@\(K\)** when ranking heuristically vs. the model.

---

## 6. RFM quintile layer (segmentation for reporting)

For **presentation and marketing alignment**, the export tooling assigns **integer scores 1–5**:

- **`R_Score`:** quintiles of **recency rank** such that **5 = most recent** (best).  
- **`F_Score` / `M_Score`:** quintiles such that **5 = highest** frequency / monetary rank.

These scores summarize the **pre-\(T\)** distribution for storytelling (Champions vs. Hibernating-style language). The predictive model uses **continuous engineered features**, not only 1–5 bins.

---

## 7. Predictive model

### 7.1 Algorithm

**XGBoost** (`binary:logistic`) is used as the primary classifier:

- Handles **nonlinearities** and **interactions** common in retail behavior.  
- Supports **`scale_pos_weight`** to counter **class imbalance** without synthetic oversampling in this implementation.

Hyperparameters are set to a sensible default capstone profile (tree depth, learning rate, estimators, column/row subsampling, L2 regularization). The project prioritizes **reproducibility** (`RANDOM_STATE`) over exhaustive tuning.

### 7.2 Intervention ranking score

Interventions are ranked by:

\[
\hat{S}_i = \hat{P}(\text{churn}_i \mid x_i) \times \text{AOV}_i
\]

This prioritizes customers who are **both likely to churn** and **material to revenue** if lost — closer to **expected monetary loss exposure** than probability alone.

---

## 8. Evaluation strategy and metrics

### 8.1 Why accuracy is not the headline

With imbalanced or threshold-driven decisions, **accuracy can hide useless models** (for example, predicting “no churn” can look accurate if churn is rare). This project therefore emphasizes:

1. **PR-AUC (average precision)** — summarizes precision–recall tradeoffs across thresholds.  
2. **ROC-AUC** — reported as a common secondary scalar (less aligned to fixed-budget targeting than PR metrics).  
3. **Precision@\(K\)** — matches operational reality: “we can contact **\(K\)** customers.” Default **\(K=500\)** in configuration.

### 8.2 Baseline comparison at the same \(K\)

The baseline ranking uses a **continuous score** derived from the heuristic flag and recency so it can be sorted for **Precision@\(K\)** comparably to \(\hat{S}\).

### 8.3 Example run (illustrative)

On one successful local run (holdout split), the pipeline printed metrics along the lines of:

- **PR-AUC** ≈ **0.61**  
- **ROC-AUC** ≈ **0.71**  
- **Precision@500** ≈ **0.51** (model) vs. **0.50** (baseline heuristic ranking)

**Important:** Exact numbers vary with **random seed**, **row cleaning**, and **library versions**. The report should always cite the **`artifacts/metrics.json`** produced on the machine used for submission.

**Also important:** The **holdout churn prevalence** can differ from **population prevalence** at \(T\) because the split is **stratified on customers**, not a census of the market. For stakeholder communication, report **population prevalence** from `customer_snapshot.csv` / `full_customer_scores.csv` separately from **test-fold** prevalence.

---

## 9. Explainable AI (XAI)

### 9.1 TreeSHAP (primary)

**TreeSHAP** is used because it is **consistent** with tree ensembles and computationally practical:

- **Global view:** summary plot exported as `artifacts/shap_summary.png` (feature importance distribution across a scored sample).  
- **Per-customer SHAP values** are included in the marketing export’s **customer sample** sheet for auditability.

### 9.2 Local narrative discipline

Local explanations are valid only when phrased **as of \(T\)** (“by September 1st, the model sees…”), because the feature vector is frozen at the observation date.

### 9.3 LIME (scope note)

This repository **does not implement LIME**. If course rubrics require LIME explicitly, add a small notebook or module that explains **one or two** customers using **the same pre-\(T\)** feature vector, and avoid example narratives that reference features not present in UCI Online Retail.

---

## 10. Marketing analytics export (paste-to-PPT workflow)

`scripts/export_marketing_bundle.py` produces:

- **`artifacts/marketing_rfm_rf_heatmap.csv`**  
- **`artifacts/marketing_rfm_rf_heatmap.xlsx`**

### 10.1 Heatmap aggregation

The export:

1. Re-scores \(\hat{P}\) for **all eligible customers** in `data/processed/customer_snapshot.csv`.  
2. Computes **TreeSHAP** values for the full feature matrix.  
3. Aggregates by **`(R_Score, F_Score)`** with:

   - **Customer count**  
   - **Total monetary** (lookback sum)  
   - **Mean \(\hat{P}\)**  
   - **Mean `M_Score`** (quintile context)  
   - **Top 1 and Top 2 drivers** by **mean absolute SHAP** within the cell

4. Expands to a **full 5×5 grid** so empty segment cells appear as zeros / blanks for **matrix paste** into slides.

### 10.2 How to use in a deck

- Use the **CSV** for quick charts in Excel/PowerPoint.  
- Use the **Excel** workbook for **definitions** + a **customer sample** appendix for QA.

---

## 11. Dashboard and business “what-if”

The Streamlit app (`streamlit_app.py`) provides:

- **Holdout metrics** and **Precision@\(K\)** sliders.  
- **PR curve** visualization (test fold).  
- **Recency × frequency** exploratory view (test customers).  
- **Top-\(K\)** table ranked by \(\hat{S}\).  
- **Global SHAP** image.  
- **What-if** panel: applies a **discount rate** to targeted customers above a **probability threshold**, and compares a simple **“revenue retained” proxy** (win-back rate × spend among targeted customers who churned in the label window) vs. **discount cost proxy**.

**Interpretation guardrail:** the what-if module uses **lookback spend** as a monetary proxy; it is a **teaching demonstration**, not a full profit-and-loss model (margins, incremental sales, and incrementality are not estimated).

---

## 12. Repository map (technical appendix)

| Path | Purpose |
|------|---------|
| `requirements.txt` | Python dependencies. |
| `src/config.py` | Dates, horizons, floors/caps, `TOP_K`. |
| `src/data.py` | Download + cleaning. |
| `src/features.py` | Customer snapshot + label + baseline fields. |
| `src/train_eval.py` | XGBoost training, metrics, artifact saves. |
| `src/shap_tools.py` | SHAP summary export. |
| `src/marketing_bundle.py` | RFM quintiles, SHAP aggregation, CSV/XLSX export. |
| `scripts/run_pipeline.py` | End-to-end refresh of processed data + artifacts. |
| `scripts/export_marketing_bundle.py` | Marketing bundle CLI. |
| `streamlit_app.py` | Interactive reporting + what-if. |
| `data/processed/customer_snapshot.csv` | Customer table at \(T\). |
| `artifacts/` | Model JSON, metrics, predictions, SHAP figure, marketing tables. |

---

## 13. Limitations, risks, and ethics

1. **Causal claims:** The model estimates **association** with future silence, not proof that an intervention **caused** retention.  
2. **Label definition:** “No purchase in Sep–Nov 2011” is not identical to **commercial churn** if customers purchase through other channels not recorded here.  
3. **CustomerID gaps:** Dropping missing IDs can bias toward identified customers.  
4. **Privacy:** Even anonymized IDs require careful handling in real deployments (storage, sharing, re-identification risk).  
5. **Discount policy:** Price-focused interventions can train customers to wait for promotions; the what-if module is illustrative.

---

## 14. Conclusions and recommended next steps

### 14.1 Conclusions

The project demonstrates a **defensible churn modeling pipeline** for transactional retail: **time-safe labels**, **transparent features**, **imbalance-aware boosting**, **ranking aligned to intervention capacity**, and **SHAP-backed segment narratives**, packaged for both **analysts** (CSV/Excel) and **stakeholders** (Streamlit).

### 14.2 Next steps (if extending beyond capstone)

1. **Rolling backtests:** move \(T\) monthly and measure stability of PR-AUC and Precision@\(K\).  
2. **Calibration:** reliability curves / isotonic calibration so \(\hat{P}\) matches observed churn rates by decile.  
3. **Uplift modeling:** estimate incremental benefit of treatment vs. control.  
4. **Production monitoring:** drift in recency/frequency distributions and SHAP shift alerts.

---

## 15. Declaration of reproducibility

To reproduce results on a clean machine:

1. Create a virtual environment and install `requirements.txt`.  
2. Run `python scripts/run_pipeline.py`.  
3. Run `python scripts/export_marketing_bundle.py`.  
4. Run `streamlit run streamlit_app.py`.  
5. Cite metrics from `artifacts/metrics.json` and include exported figures/tables from `artifacts/`.

---

*End of report draft.*
