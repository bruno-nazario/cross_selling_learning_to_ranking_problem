# Health Insurance Cross-Sell Prediction
<p align="center">
  <img src="https://insurance.phonepe.com/static/b9255dbb33d672b33828a697b2a55f45/836bc/basics_of_health_insurance_blog.webp">
</p>


> Machine Learning project to predict customer interest in vehicle insurance cross-selling using Learning-to-Rank approach. 

## Business Problem
An insurance company needs to identify which of their existing health insurance customers would be most interested in purchasing vehicle insurance. This cross-selling opportunity represents significant revenue potential, but requires targeted marketing to be cost-effective. The challenge is to build a predictive model that ranks customers by their likelihood to purchase, enabling the company to optimize their marketing campaigns and maximize ROI by focusing on the most promising prospects.

### Overview 
**Source:** [Kaggle - Health Insurance Cross Sell Prediction](https://www.kaggle.com/datasets/anmolkumar/health-insurance-cross-sell-prediction)

This is a classification problem, especifically a Learning-to-Rank problem. The target variable is a binary variable, indicating whether a customer is interested in purchasing a vehicle insurance policy.

### Data Fields
* **id** - Unique customer identifier
* **Gender** - Customer gender (Male/Female)
* **Age** - Customer age
* **Driving_License** - Whether customer has driving license (0/1)
* **Region_Code** - Customer region identifier
* **Previously_Insured** - Whether customer had vehicle insurance before (0/1)
* **Vehicle_Age** - Age of customer's vehicle (< 1 Year, 1-2 Year, > 2 Years)
* **Vehicle_Damage** - Whether customer's vehicle was damaged in past (Yes/No)
* **Annual_Premium** - Annual premium paid for health insurance
* **Policy_Sales_Channel** - Channel through which policy was sold
* **Vintage** - Number of days customer associated with company
* **Response** - Whether customer is interested in vehicle insurance (0/1) [Target Variable]

## Project Stages

### 1. Data Description
Initial data exploration revealing 381,109 customers with 12 features. Key findings:
* No missing values or duplicates
* Mixed data types requiring preprocessing
* Annual premium shows high variability with outliers. Other variables shows moderate range of values

### 2. Exploratory Data Analysis (EDA)
Univariate, bivariate and multivariate analyses were carried out. To do this, graphs were constructed to help understand the behavior of the variables.

#### Univariate Analysis
* Target class imbalance: 87.8% not interested vs 12.2% interested
* Customer age distribution peaks at 24-28 years
* Annual premium right-skewed with median ~31K
* 50% of customers has a vehicle damage

![jpg](img/1.png)

#### Bivariate Analysis
* Female clients has less interest in vehicle insurance
* Middle-aged customers (30-50) show highest conversion rates
* Clients that already has insurance has less interest in get a new one (which seems to me vety counter-intuitive)
* Clients with older vehicles show higher purchase intent
* Customers with damaged vehicles 3.5x more likely to buy insurance

![jpg](img/2.png)

#### Multivariate Analysis

![jpg](img/3.png)

### 3. Data Preprocessing
Applied multiple preprocessing techniques such as Encoding and Scaling.  MinMaxScaler for age/vintage, StandardScaler for annual premium,Target encoding for region codes, frequency encoding for sales channels. Also, was used a 80/20 train-test split to train the models. 

### 4. Feature Selection

Here, I used a ExtraTreeClassifier to select the 7 most important features. In this moment, we took into account the correlation between features and the EDA.

![jpg](img/4.png)

### 5. Machine Learning Modeling

In this step, multiple algorithms was used to predict the target variable. The ideia was to see which are the best model to rank the customers so that the company can target the most promising ones.

Based on that, the models selected for this was KNN, Logistic Regression, Extra Tree Classifier, Random Forest, LGBM and XGBoost.

All the models were evaluate in the same metrics. The metrics used were:
* Precision
* Recall
* F1-Score
* ROC AUC
* Lift

![jpg](img/5.png)
![jpg](img/6.png)


### 6. Hyperparameter Fine Tunning

Bayesian Optimization was used to find the best parameters for XGBoost and LGBM (The best models in the previous step).

![jpg](img/7.png)

As we could see on the image above, XGBoost became the best model after the fine tunning. The difference is not so impressive, but it is still a improvement.

* **AUC-ROC**: 0.859
* **Precision@2000**: 0.442 (44.2% of top 2000 customers interested)
* **Lift**: 3.54x better than random selection

### 7. Business Performance Evaluation
That's the best part and the most important one. Here we convert ML metrics into real business metrics.

> *The results in this section are based on some parameters such as acquisition cost, conversion rate, average premium and profit margin. I don't have this information about the company so I'm making some assumptions based on the business context and segment. The values were based on brazilian reality (my reality). If someone wants to use diferent values to test, just have to change on BusinessImpactAnalyzer class. 

* Acquisition cost =  R$3
* Conversion rate = 8%
* Average premium = R$2500
* Profit margin = 20%

#### Strategy Comparison Analysis
Comparing ML-driven targeting against traditional random outreach:

| Campaign Size | ML Strategy | Random Strategy | Improvement |
|---------------|-------------|-----------------|-------------|
| **1,000 contacts** | | | |
| Interest Rate | 45.2% | 12.5% | +261% |
| Conversions | 36 policies | 10 policies | +260% |
| Revenue | R$ 18,080 | R$ 4,998 | +262% |
| Net Profit | R$ 15,080 | R$ 1,998 | +655% |
| ROI | 502.7% | 66.6% | +436pp |

ML targeting maintains superior performance across all campaign sizes, with optimal ROI achieved at 1,000 contacts.

![jpg](img/8.png)

#### Optimal Threshold Analysis
The model identifies the most profitable customer scoring threshold:

* Score Threshold: 0.492
* Customers to Contact: 5 highest-scored prospects
* Expected ROI: 700%
* Net Profit: R$ 105


#### Executive Summary 

* **Primary Strategy**: Target top 1,000 customers ranked by ML model
* **Expected Outcome**: 45.2% will express interest
* **Financial Impact**: R$ 15,080 net profit from R$ 3,000 investment
* **Efficiency Gain**: 3.6x more effective than random selection

#### Scale Options

| Scale Level | Business Case | ROI | Risk Level |
|-------------|---------------|-----|------------|
| **Conservative (1K)** | Proven ROI, manageable risk | 502.7% | Low |
| **Moderate (2K)** | Balanced growth and returns | 489.3% | Low-Medium |
| **Aggressive (5K+)** | Market expansion focus | 457.3% | Medium |


### 8. Model Deploy
Created a production-ready Flask API RESTful with error handling and monitoring capabilities.
The deployment consists of three main components:

#### 1. HealthInsurance Class (health_insurance.py)
Complete ML pipeline encapsulation with automatic artifact loading. 

![jpg](img/9.png)

#### 2. Flask API (api.py)
API with health checks and error handling.

![jpg](img/10.png)

#### 3. API Testing (test_api.py)
Comprehensive testing suite for validation.

The production deployment provides a Flask API that automatically loads all preprocessing components and the trained model, enabling real-time customer scoring and batch processing for marketing campaigns.

## Conclusion

This machine learning project transformed insurance cross-selling from broad marketing into precision-targeted campaigns, achieving 3.5x improvement in customer targeting efficiency and 502% ROI through systematic methodology. The production-ready Flask API and comprehensive business analysis framework enable immediate implementation and continuous campaign optimization, demonstrating clear translation of technical model performance into measurable business value. Future iterations could explore additional CRISP-DM cycles for performance enhancement and complementary models for customer volume prediction to further optimize the cross-selling ecosystem.

I enjoyed a lot of this project and I'm very happy to share it with you. Hope you enjoy too!