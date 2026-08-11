# SmartCard Customer Clustering

> **Unsupervised Machine Learning | Customer Segmentation | PCA | Agglomerative Clustering**

An unsupervised ML project that segments **2,240 SmartCard customers** based on demographics, purchasing behaviour, engagement, and campaign response.

## Highlights

* Data cleaning and feature engineering
* Categorical encoding and standardization
* PCA dimensionality reduction
* Elbow Method and Silhouette Score analysis
* K-Means and Agglomerative Clustering
* **4 business-oriented customer segments**

## Dataset

**File:** `smartcart_customers.csv`
**Records:** 2,240 | **Original Features:** 22

| Feature               | Description                  |
| --------------------- | ---------------------------- |
| `ID`                  | Unique customer identifier   |
| `Year_Birth`          | Customer's year of birth     |
| `Education`           | Education level              |
| `Marital_Status`      | Marital status               |
| `Income`              | Annual income                |
| `Kidhome`             | Number of children           |
| `Teenhome`            | Number of teenagers          |
| `Dt_Customer`         | Customer enrollment date     |
| `Recency`             | Days since last purchase     |
| `MntWines`            | Spending on wine             |
| `MntFruits`           | Spending on fruit            |
| `MntMeatProducts`     | Spending on meat             |
| `MntFishProducts`     | Spending on fish             |
| `MntSweetProducts`    | Spending on sweets           |
| `MntGoldProds`        | Spending on gold products    |
| `NumDealsPurchases`   | Purchases using deals        |
| `NumWebPurchases`     | Website purchases            |
| `NumCatalogPurchases` | Catalog purchases            |
| `NumStorePurchases`   | Store purchases              |
| `NumWebVisitsMonth`   | Monthly website visits       |
| `Complain`            | Customer complaint indicator |
| `Response`            | Campaign response indicator  |

### Engineered Features

| Feature                | Description                                     |
| ---------------------- | ----------------------------------------------- |
| `Age`                  | Age derived from `Year_Birth`                   |
| `Customer_Tenure_Days` | Tenure derived from `Dt_Customer`               |
| `Total_Spending`       | Combined spending across six product categories |
| `Total_Children`       | Children + teenagers                            |
| `Living_With`          | Grouped living status from `Marital_Status`     |

## ML Pipeline

```text
Customer Data
     ↓
Cleaning & Feature Engineering
     ↓
Encoding & Standardization
     ↓
PCA (3 Components)
     ↓
Cluster Analysis
     ↓
Agglomerative Clustering
     ↓
4 Customer Segments
```

## Final Model

```python
AgglomerativeClustering(
    n_clusters=4,
    linkage="ward"
)
```

Clustering is performed on the **3 PCA components**.

## Customer Segments

| Cluster | SmartCard Segment              | Profile                                                                               |
| ------: | ------------------------------ | ------------------------------------------------------------------------------------- |
|       0 | **SmartCard Family Savers**    | Lower-income partner households with lower spending and more children.                |
|       1 | **SmartCard Premium Partners** | Higher-income partner households with strong multi-channel purchasing.                |
|       2 | **SmartCard Solo Savers**      | Lower-income customers living alone with relatively low spending.                     |
|       3 | **SmartCard Elite Singles**    | Higher-income customers living alone with high spending and strong campaign response. |

> Cluster names are business interpretations of the discovered groups, not original dataset labels.

## Project Structure

```text
SmartCard-Customer-Clustering/
├── smartcart.ipynb
├── smartcart_customers.csv
└── README.md
```

## Technologies

**Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn**

**PCA · K-Means · Agglomerative Clustering**

## Run Locally

```bash
pip install pandas numpy matplotlib seaborn scikit-learn kneed jupyter
jupyter notebook
```

Open `smartcart.ipynb` and run the cells sequentially.

## Business Applications

* Personalized marketing
* Customer targeting
* Campaign optimization
* Premium customer identification
* Customer retention
* Product recommendations

## Author

**Prerna Varshney**

## License

This project is licensed for use, modification, and distribution with appropriate attribution.






<!-- # 🛒 SmartCard Customer Clustering

> 🧠 **Unsupervised Machine Learning | Customer Segmentation | PCA + Agglomerative Clustering**

A customer segmentation project that uses **unsupervised machine learning** to discover meaningful customer groups from purchasing behaviour, demographics, engagement, and campaign response data.

The goal is to transform raw customer data into **actionable SmartCard customer segments**. 🎯

---

## 🚀 Project Highlights

* 🧹 Data cleaning & preprocessing
* ⚙️ Feature engineering
* 🔤 Categorical encoding
* 📏 Feature scaling
* 📉 PCA dimensionality reduction
* 🔍 Elbow & Silhouette analysis
* 🤖 Agglomerative Clustering
* 👥 4 customer segments
* 🏷️ Business-friendly SmartCard cluster names

---

## 📊 Dataset

**File:** `smartcart_customers.csv`

The dataset contains **2,240 customer records** and **22 features** describing customer demographics, household information, purchasing behaviour, shopping channels, website engagement, complaints, and campaign response.

### 📋 Complete Dataset Features

|  # | Feature               | Description                                              |
| -: | --------------------- | -------------------------------------------------------- |
|  1 | `ID`                  | Unique customer identifier                               |
|  2 | `Year_Birth`          | Customer's year of birth                                 |
|  3 | `Education`           | Customer's education level                               |
|  4 | `Marital_Status`      | Customer's marital status                                |
|  5 | `Income`              | Customer's annual income                                 |
|  6 | `Kidhome`             | Number of children in the household                      |
|  7 | `Teenhome`            | Number of teenagers in the household                     |
|  8 | `Dt_Customer`         | Date when the customer enrolled                          |
|  9 | `Recency`             | Number of days since the customer's last purchase        |
| 10 | `MntWines`            | Amount spent on wine products                            |
| 11 | `MntFruits`           | Amount spent on fruit products                           |
| 12 | `MntMeatProducts`     | Amount spent on meat products                            |
| 13 | `MntFishProducts`     | Amount spent on fish products                            |
| 14 | `MntSweetProducts`    | Amount spent on sweet products                           |
| 15 | `MntGoldProds`        | Amount spent on gold products                            |
| 16 | `NumDealsPurchases`   | Number of purchases made using a deal                    |
| 17 | `NumWebPurchases`     | Number of purchases made through the website             |
| 18 | `NumCatalogPurchases` | Number of purchases made through the catalog             |
| 19 | `NumStorePurchases`   | Number of purchases made in physical stores              |
| 20 | `NumWebVisitsMonth`   | Number of website visits per month                       |
| 21 | `Complain`            | Indicates whether the customer made a complaint          |
| 22 | `Response`            | Indicates whether the customer responded to the campaign |

### 🗂️ Feature Categories

The 22 features can be grouped into the following categories:

#### 👤 Customer Demographics

* `ID`
* `Year_Birth`
* `Education`
* `Marital_Status`
* `Income`

#### 🏠 Household Information

* `Kidhome`
* `Teenhome`

#### 📅 Customer Relationship

* `Dt_Customer`
* `Recency`

#### 🛍️ Product Spending

* `MntWines`
* `MntFruits`
* `MntMeatProducts`
* `MntFishProducts`
* `MntSweetProducts`
* `MntGoldProds`

#### 🛒 Purchasing Behaviour

* `NumDealsPurchases`
* `NumWebPurchases`
* `NumCatalogPurchases`
* `NumStorePurchases`

#### 🌐 Digital Engagement

* `NumWebVisitsMonth`

#### 📢 Customer Feedback & Campaign

* `Complain`
* `Response`

### ⚙️ Engineered Features

In addition to the original CSV features, the notebook derives several features for customer segmentation:

| Feature                | Description                                                           |
| ---------------------- | --------------------------------------------------------------------- |
| `Age`                  | Customer age derived from `Year_Birth`                                |
| `Customer_Tenure_Days` | Customer relationship duration derived from `Dt_Customer`             |
| `Total_Spending`       | Combined spending across all six product categories                   |
| `Total_Children`       | Combined number of children and teenagers in the household            |
| `Living_With`          | Grouped household/living-status feature derived from `Marital_Status` |

These engineered features, together with encoded categorical variables and standardized numerical features, are used as inputs to the PCA and clustering pipeline.


---

## 🧪 Machine Learning Pipeline

```text
Raw Customer Data
       ↓
Data Cleaning
       ↓
Feature Engineering
       ↓
Categorical Encoding
       ↓
StandardScaler
       ↓
PCA (3 Components)
       ↓
Agglomerative Clustering
       ↓
4 SmartCard Customer Segments
```

---

## 🤖 Clustering Model

The final segmentation uses:

```python
AgglomerativeClustering(
    n_clusters=4,
    linkage="ward"
)
```

The clustering is performed on the **3 PCA components** generated from the standardized feature set.

---

## 👥 SmartCard Customer Segments

| Cluster | SmartCard Segment              | Customer Profile                                                                      |
| ------: | ------------------------------ | ------------------------------------------------------------------------------------- |
|    🟢 0 | **SmartCard Family Savers**    | Lower-income partner households with lower spending and more children.                |
|    🔵 1 | **SmartCard Premium Partners** | Higher-income partner households with strong multi-channel purchasing.                |
|    🟡 2 | **SmartCard Solo Savers**      | Lower-income customers living alone with relatively low spending.                     |
|    🟣 3 | **SmartCard Elite Singles**    | Higher-income customers living alone with high spending and strong campaign response. |

> 💡 **Note:** Cluster names are business-friendly interpretations of the discovered groups. They are not labels from the original dataset.

---

## 📁 Project Structure

The project contains only these three files:

```text
SmartCard-Customer-Clustering/
│
├── 📓 smartcart.ipynb
├── 📊 smartcart_customers.csv
└── 📖 README.md
```

### 📓 `smartcart.ipynb`

Complete Jupyter Notebook containing the data preprocessing, feature engineering, visualization, PCA, cluster analysis, and machine learning workflow.

### 📊 `smartcart_customers.csv`

Original customer dataset used for clustering.

### 📖 `README.md`

Project documentation and overview.

---

## 🛠️ Technologies

🐍 **Python**

📦 **Pandas** • **NumPy**

📊 **Matplotlib** • **Seaborn**

🤖 **Scikit-learn**

🔬 **PCA** • **K-Means** • **Agglomerative Clustering**

---

## ▶️ How to Run

### 1️⃣ Clone the project

```bash
git clone https://github.com/PrernaVarshneySophomore/SmartCard_Customer_Clustering.git
cd SmartCard-Customer-Clustering
```

### 2️⃣ Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn kneed jupyter
```

### 3️⃣ Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
smartcart.ipynb
```

Make sure `smartcart_customers.csv` is in the same project directory.

---

## 💼 Business Applications

The discovered customer segments can help with:

🎯 Personalized marketing

🛍️ Customer targeting

💎 Premium customer identification

📢 Campaign optimization

🤝 Customer retention

🛒 Product recommendations

---

## 👩‍💻 Author

**Prerna Varshney**

💡 *AI / Machine Learning Project — SmartCard Customer Segmentation*

---

## 📜 License

You are free to use, modify, and distribute this project with appropriate attribution.

---

### ⭐ If you find this project useful, consider giving it a star!

**Built with Python & Machine Learning ❤️** -->
