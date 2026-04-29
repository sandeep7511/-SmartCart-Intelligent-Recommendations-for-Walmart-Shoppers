# SmartCart: Intelligent Recommendations for Walmart Shoppers

> **Module:** LB 2114 – Fundamentals of Data Mining  
> **Program:** BSc in Applied Data Science Communication  
> **Institution:** General Sir John Kotelawala Defence University  
> **Authors:** K. A. U. S. Perera · N. Y. M. Narathota · M. W. R. S. De Silva

---

##  Overview

SmartCart is a **hybrid product recommendation system** built on Walmart's retail dataset. It combines two complementary data mining techniques — **Association Rule Mining (ARM)** and **Content-Based Filtering (CBF)** — to generate intelligent, personalized product recommendations.

The system uncovers purchase patterns and product affinities within transactional data, providing both item-level similarity recommendations and category-level cross-selling insights. An interactive **Streamlit web app** is included for exploring the mined association rules.

---

##  Project Structure

```
Task1_SmartCart/
│
├── walmart-products.csv        # Source dataset (1000 rows × 44 columns)
├── rule_miner.py               # Association Rule Mining module
├── app.py                      # Streamlit interactive dashboard
├── SmartCart_Analysis.ipynb    # Main Jupyter Notebook (full pipeline)
└── README.md
```

---

##  Dataset

- **Source:** [luminati-io/eCommerce-dataset-samples on GitHub](https://github.com/luminati-io/eCommerce-dataset-samples?tab=readme-ov-file)
- **File:** `walmart-products.csv`
- **Size:** 1,000 rows × 44 columns
- **Key features used:**

| Column | Description |
|---|---|
| `product_id` | Unique product identifier |
| `product_name` | Name of the product |
| `category_name` | Product category |
| `final_price` | Price in USD |
| `rating` | Customer rating (1–5) |

---

##  Requirements

Install all dependencies with:

```bash
pip install pandas numpy scikit-learn mlxtend matplotlib seaborn networkx streamlit
```

| Library | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | MinMaxScaler, cosine similarity |
| `mlxtend` | Apriori algorithm, TransactionEncoder |
| `matplotlib` / `seaborn` | Visualizations |
| `networkx` | Association rule network graphs |
| `streamlit` | Interactive web dashboard |

---

##  How to Run

### 1. Run the Jupyter Notebook
Open `SmartCart_Analysis.ipynb` in Jupyter and run all cells sequentially to reproduce the full analysis.

### 2. Launch the Streamlit App
Ensure `rule_miner.py` and `app.py` are in the same directory alongside `walmart-products.csv`, then run:

```bash
streamlit run app.py
```

---

##  Methodology

### Data Preprocessing
- Converted `final_price` and `rating` to numeric types using `pd.to_numeric()` with `errors='coerce'`
- Dropped rows with missing values in critical fields (`product_id`, `product_name`, `category_name`, `final_price`, `rating`)
- Removed entries with product names or categories ≤ 3 characters (noise/placeholders)

### 1️ Association Rule Mining (ARM)
Since the dataset lacked explicit transaction IDs, **100 artificial sessions** were simulated using `numpy.random.randint()`. Product categories per session were one-hot encoded using `TransactionEncoder`, then processed by the **Apriori algorithm**:

- **Minimum support:** 0.02
- **Metric:** Lift (threshold ≥ 1.0)
- **Output:** Rules sorted by confidence in descending order

### 2️ Content-Based Filtering (CBF)
Product features (`final_price`, `rating`) were normalized using **MinMaxScaler** and similarities computed via **cosine similarity**. The recommender function:
1. Accepts a product name as input
2. Retrieves its similarity scores against all other products
3. Returns the top-N most similar products (default N=5)

### 3️ Hybrid Recommender
The hybrid system merges both approaches:
- **Content-based layer** → finds similar products by price and rating
- **Association-rule layer** → finds complementary categories frequently bought together

---

##  Visualizations

| Visualization | Description |
|---|---|
| **Association Rules Network** | Directed graph where nodes = categories, edges = rules, thickness = confidence |
| **Support vs Confidence Plot** | Scatter plot with point size encoding lift values |
| **Streamlit – Data Table** | Filterable table of all generated rules |
| **Streamlit – Heatmap** | Antecedent × Consequent matrix colored by lift or confidence |
| **Streamlit – Top Rules Chart** | Bar chart of top 10 rules by confidence |

---

##  Example Output

**Query:** `hybrid_recommender("Jockey Women's Rib Knit Tee")`

**Content-Based Recommendations** (top 5 by cosine similarity on price & rating):

| Product | Price (scaled) | Rating (scaled) |
|---|---|---|
| Keevoom Mens Slim Fit Dress Pants | 0.011 | 0.75 |
| SGI Bedding 16 Inch Wrap Around Bed Skirt | 0.013 | 0.85 |
| Whale Flotilla Microfiber Twin Size | 0.013 | 0.85 |
| Feather & Stitch 2 Piece Pillowcase Set | 0.014 | 0.95 |

**Frequently Bought Together with 'Tshirts for Women':**
`Colored Sheets`, `Womens Workwear Blouses`, `Womens Workout Shirts`, `Halloween Themed Clothing`, `Womens Blouses`

---

##  Key Findings

- Most association rules clustered in the **low-support region**, consistent with diverse retail purchase behavior
- Rules with **low support but high lift** represent rare but highly meaningful associations
- Content-based filtering alone showed limitations due to relying only on numerical features (price & rating) — richer text/image features would improve quality
- The **hybrid approach** balances personalization and diversity, making it suitable for real-world e-commerce deployment

---

##  Future Improvements

- Incorporate textual features (product descriptions, specifications) via TF-IDF or sentence embeddings
- Integrate collaborative filtering using real user-level purchase history
- Evaluate recommendation quality using precision@K and recall@K metrics
- Deploy the Streamlit app to Streamlit Cloud for public access

---

##  References

- [Streamlit Tutorial – DataCamp](https://www.datacamp.com/tutorial/streamlit)
- [Content-Based & Collaborative Filtering – YouTube](https://www.youtube.com/watch?v=v90un9ALRzw)
- [Streamlit: The Fastest Way To Build Python Apps – YouTube](https://www.youtube.com/watch?v=D0D4Pa22iG0)
