import pandas as pd
import matplotlib.pyplot as plt
import glob
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import classification_report, roc_auc_score, cohen_kappa_score
FOLDER = "/Users/************/Documents/Masters in Data Analytics NCI Main/Semester 2/Macheine Learning/Dataset"
files = glob.glob(FOLDER + "/*.csv")
print ("Files found:", files)
tables = []
for file in files:
    table = pd.read_csv(file, low_memory=False)
    table.columns = table.columns.str.strip().str.lower().str.replace(" ", "_").str.replace("?", "")
    tables.append(table)
data = pd.concat(tables)
print(data.columns.tolist())

***Data Cleaning***
data["date_received"] = pd.to_datetime(data["date_received"], format="mixed")
data = data[data["date_received"].dt.year ==2025]
data = data.dropna(subset=["consumer_complaint_narrative", "company_response_to_consumer"])
data = data[data["company_response_to_consumer"].str.startswith("Closed")]
data = data[data["product"].str.contains("Credit report", case=False)]
