import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import log_loss
import matplotlib.pyplot as plt

def load_data():

    url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%203/data/ChurnData.csv"
    data = pd.read_csv(url)

    return data


def preprocessing(data):
        
    data = data[['tenure', 'age', 'address', 'income', 'ed', 'employ', 'equip', 'churn']]
    data.loc[:, 'churn'] = data['churn'].astype('int')
    X_data = np.asarray(data[['tenure', 'age', 'address', 'income', 'ed', 'employ', 'equip']])
    y_data = np.asarray(data['churn'])
    X_norm = StandardScaler().fit(X_data).transform(X_data)

    return data, X_norm, y_data


def train_model(x, y):

    X_train, X_test, y_train, y_test = train_test_split( x, y, test_size=0.2, random_state=4)
    
    LR = LogisticRegression().fit(X_train,y_train)

    #Predict
    yhat = LR.predict(X_test)

    #Prediction probability
    yhat_prob = LR.predict_proba(X_test)

    #Visualise coefficients importance

    coefficients = pd.Series(LR.coef_[0], index=churn_df.columns[:-1])
    coefficients.sort_values().plot(kind='barh')
    plt.title("Feature Coefficients in Logistic Regression Churn Model")
    plt.xlabel("Coefficient Value")
    plt.show()

    #Print performance evaluation

    print(log_loss(y_test, yhat_prob))


if __name__ == "__main__":

    churn_df = load_data()
    churn_df, X_norm, y = preprocessing(churn_df)
    train_model(X_norm, y)