# CustomerMind AI

### Intelligent Customer Insight Engine for Fashion & Retail

![Python](https://img.shields.io/badge/Python-3.12-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red) ![Gemini](https://img.shields.io/badge/Gemini-Generative_AI-blue) ![Domain](https://img.shields.io/badge/Domain-CRM%20%26%20Analytics-teal)

CustomerMind AI is an LLM-powered customer intelligence project that transforms unstructured fashion retail reviews into structured customer insights, prioritized product issues, and suggested business actions. It combines prompt engineering, data analytics, output validation, and interactive visualization.

Developed by **Eylül Nesli, Cansu Aydemir, and Ayşe Nazlı Yılmaz** as a Prompt Engineering & Generative AI course project (2026) at Bahçeşehir University.

![CustomerMind AI overview](screenshots/overview.png)

## Business problem

Retail companies receive large volumes of customer feedback. Star ratings alone cannot explain why customers are dissatisfied, which product attributes matter most, or which problems deserve immediate attention. CustomerMind AI explores how generative AI can support CRM, customer experience, and product teams by extracting actionable information from review text.

## Key features

- Overall sentiment classification: Positive, Negative, Neutral, and Mixed.
- Multi-label topic extraction and aspect-level sentiment analysis.
- Extraction of expressed customer needs and complaints.
- Complaint severity classification and heuristic issue prioritization.
- Exact-text evidence verification against original reviews.
- AI-generated business action suggestions for human review.
- Comparative evaluation of three prompt strategies.
- Interactive Streamlit dashboard with filters, review exploration, and CSV exports.

## Dataset

The project uses the [Women's E-Commerce Clothing Reviews dataset](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews), containing 23,486 original records and 11 columns, including review text, ratings, age, and product categories.

Preprocessing removes missing or blank review text, standardizes column names, and handles missing metadata. A reproducible rating-balanced sample of 100 reviews (20 per rating from 1 to 5) is selected using random seed 42. The same first 30 sampled reviews are used for comparative prompt evaluation. Ratings are retained for analysis but are not supplied to the LLM.

The balanced sample is designed for experimentation, not for estimating population-level customer satisfaction.

## System architecture

```mermaid
flowchart TD
    A[Raw customer reviews] --> B[Preprocessing and sampling]
    B --> C[Gemini LLM and prompt strategies]
    C --> D[JSON and schema validation]
    D --> E[Exact-text evidence verification]
    E --> F[Customer analytics engine]
    F --> G[Streamlit dashboard]
    C --> H[Reference-based prompt evaluation]
    H --> G
```

## Prompt engineering methodology

| Strategy | Approach |
|---|---|
| Zero-shot | Direct instructions with unconstrained textual output |
| Structured | CRM analyst role, fixed topic taxonomy, severity definitions, JSON schema, and evidence instructions |
| Few-shot | Structured instructions with synthetic examples and refined sentiment decision rules |

All strategies use the same Gemini model (`gemini-3.5-flash-lite`) and the same 30 reviews for comparison. Zero-shot sentiment labels are extracted from text using a regular expression. Structured outputs are validated with Pydantic, and evidence quotations are checked for exact substring matches.

The few-shot strategy is also applied to the full 100-review sample for the business analytics dashboard. The reference annotations are AI-assisted and should not be interpreted as independently expert-validated ground truth.

### Topic taxonomy

Size & Fit · Fabric & Material · Product Quality · Design & Style · Comfort · Price & Value · Color & Appearance · Return & Refund · Other

## Experimental results

### Sentiment classification (30 reviews)

| Metric | Zero-shot | Structured | Few-shot |
|---|---:|---:|---:|
| Accuracy | 73.33% | 70.00% | **86.67%** |
| Macro precision | 79.49% | 79.49% | **87.50%** |
| Macro recall | 85.19% | 80.42% | **89.68%** |
| Macro F1 | 75.66% | 73.10% | **86.71%** |
| Correct predictions | 22/30 | 21/30 | **26/30** |
| Valid predictions | 30/30 | 29/30 | 29/30 |

![Sentiment performance](screenshots/prompt_evaluation.png)

### Advanced evaluation (30 reviews)

| Metric | Structured | Few-shot |
|---|---:|---:|
| Topic micro precision | **90.82%** | 90.11% |
| Topic micro recall | **83.96%** | 77.36% |
| Topic micro F1 | **87.25%** | 83.25% |
| Severity accuracy | **90.00%** | 73.33% |
| JSON validity | 100% | 100% |
| Schema validity | 96.67% | 96.67% |
| Fully grounded review rate | **86.67%** | 70.00% |
| Exact evidence match rate | **97.17%** | 91.40% |

![Advanced performance](screenshots/advanced_performance.png)

Few-shot prompting achieved the strongest sentiment performance, improving accuracy by 13.33 percentage points over zero-shot prompting. Structured prompting achieved stronger topic extraction, severity classification, and exact evidence matching. These results suggest that prompt design should be tailored to the specific task rather than assuming one strategy is universally superior.

Advanced metrics are not directly comparable with the unconstrained zero-shot output. Invalid predictions count as incorrect in sentiment and severity accuracy. Macro sentiment metrics cover the three classes represented in the reference set.

## Customer analytics results

The 100-review few-shot analysis produced 99 schema-valid reviews, 281 exact-text-verified aspect records, 295 customer need records, 190 complaint records, and 204 generated business action records. These are extracted records, not counts of unique customers or independently verified business recommendations.

Among the 99 valid reviews, 45 were classified as Negative, 29 as Mixed, and 25 as Positive.

### Issue prioritization

The heuristic priority score is calculated as:

**Priority score = complaint frequency × average severity weight**

Severity weights: None = 0, Low = 1, Medium = 2, High = 3. Frequency counts distinct reviews with negative or mixed evidence-verified aspects for a topic. Review-level severity is applied to those topics.

| Topic | Affected reviews | Priority score |
|---|---:|---:|
| Size & Fit | 39 | 81 |
| Design & Style | 28 | 61 |
| Product Quality | 19 | 49 |
| Fabric & Material | 17 | 45 |
| Color & Appearance | 12 | 30 |

Size & Fit is the highest-priority issue under this framework, while Design & Style is the most frequently discussed topic (63 reviews). Potential business responses include improving size guidance, reviewing product design feedback, and strengthening quality checks. These suggestions require business and human validation.

![Issue prioritization](screenshots/issue_prioritization.png)

## Dashboard

| Page | Function |
|---|---|
| Overview | KPIs, sentiment distribution, and executive insights |
| Sentiment & Topics | Interactive filters, topic frequency, and aspect-level sentiment |
| Issue Prioritization | Frequency, severity, and priority ranking |
| Customer Insights | Needs, complaints, suggested actions, review explorer, and CSV downloads |
| Prompt Evaluation | Comparative metrics, confusion matrices, and experimental limitations |

<details>
<summary>Additional dashboard screenshots</summary>

![Executive insights](screenshots/executive_insights.png)
![Sentiment and topics](screenshots/sentiment_topics.png)
![Aspect-level evidence](screenshots/aspect_level_evidence.png)
![Frequency and severity](screenshots/frequency_severity.png)
![Customer insights](screenshots/customer_insights.png)
![Confusion matrix](screenshots/confusion_matrix.png)

</details>

## Technology stack

Python 3.12, Pandas, NumPy, Google Gen AI SDK, Pydantic, scikit-learn, Streamlit, Plotly, python-dotenv, Git and GitHub.

## Project structure

```text
CustomerMindAI/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── data/                 # Local dataset and prepared samples
├── prompts/
│   ├── zero_shot.txt
│   ├── structured.txt
│   └── few_shot.txt
├── src/
│   ├── preprocessing.py
│   ├── sampling.py
│   ├── llm_analyzer.py
│   ├── validation.py
│   ├── batch_analyzer.py
│   ├── zero_shot_parser.py
│   ├── customer_analytics.py
│   ├── performance_evaluation.py
│   └── advanced_evaluation.py
├── outputs/              # Generated analysis results
├── evaluation/           # Reference annotations and evaluation metrics
└── screenshots/          # Dashboard images
```

## Getting started

Create a Python virtual environment and install dependencies from the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Run the dashboard

If the required analytics CSVs, evaluation CSVs and confusion matrices, and `data/sampled_reviews.csv` are available locally, run:

```powershell
python -m streamlit run app.py
```

Open `http://localhost:8501`. The dashboard reads saved results and does not require an API key or new LLM calls.

### Reproduce the analysis

1. Obtain the original dataset from Kaggle and place `Womens Clothing E-Commerce Reviews.csv` in `data/`.
2. Create a local `.env` file containing `GEMINI_API_KEY=your_api_key_here`. Never commit this file.
3. Prepare the data:

```powershell
python src/preprocessing.py
python src/sampling.py
```

4. In `src/batch_analyzer.py`, set `PROMPT_TYPE` and `LIMIT` for each run: `zero_shot` / 30, `structured` / 30, and `few_shot` / 100. Run the following command after each configuration:

```powershell
python src/batch_analyzer.py
```

The batch script saves progress and skips completed review IDs. Use a separate backup of previous outputs when conducting a fresh experiment. API access, model availability, and generated outputs may vary.

5. With the original reference annotations (`evaluation/ground_truth_our.csv`) available locally, run:

```powershell
python src/zero_shot_parser.py
python src/customer_analytics.py
python src/performance_evaluation.py
python src/advanced_evaluation.py
python -m streamlit run app.py
```

Dataset-derived files should only be redistributed if permitted by the source terms. If the original reference annotations are unavailable, a new annotation process is required; results may not reproduce the reported scores exactly.

## Limitations and future work

- Small evaluation sample with no Neutral reference examples.
- AI-assisted annotations without independent expert validation.
- Rating-balanced sampling limits population-level interpretation.
- Exact evidence matching does not establish semantic correctness.
- Multiple prompt changes prevent isolating the effect of few-shot examples.
- Issue prioritization is heuristic, not a validated financial risk model.
- Model outputs may vary between runs.

Future work includes independent human annotation, larger evaluation sets, semantic evidence validation, and testing a hybrid strategy that combines few-shot sentiment classification with structured topic and severity extraction.

## Project Team

- **Eylül Nesli** — [GitHub](https://github.com/eylulnesli) · [LinkedIn](https://www.linkedin.com/in/eylulnesli)
- **Cansu Aydemir**
- **Ayşe Nazlı Yılmaz**

Bahçeşehir University — Prompt Engineering & Generative AI, 2026.
