# hello-SA1
# Comment: @global-owner1 @global-owner2 will be requested for review if a pull-request opened
GH Repository1 on Sentiment Analysis
Hybrid RBF feature map and SMOTE for minority-aware tweet data sentiment analysis
Code and results for the paper "Minority Aware Sentiment Analysis of Social Media Using a Hybrid Framework with RBF Feature Map and SMOTE Balancing".

Run order (from the repository root, after placing the TweetEval sentiment text and label files in data/):

**python code/prepare_data.py**: builds artifacts/refined_1800.csv and the cleaned official test split.

**python code/run_experiments.py**: nested 5x3 cross validation for all 11 models; writes fold, grid and out-of-fold outputs.

**python code/external_eval.py**: trains on the 1800 records, scores on the official TweetEval test split.

**python code/analyse_oof.py**: per-class metrics and paired bootstrap.

**python code/make_figures.py**: Figures 1 and 2 and the consolidated results table.

**Data**: TweetEval (cardiffnlp/tweeteval), sentiment task. 
The raw data are not redistributed here. 

**Environment**: Python with scikit-learn 1.5.2, imbalanced-learn 0.14.2, xgboost 3.4.1, pandas, matplotlib. Seed 42.
