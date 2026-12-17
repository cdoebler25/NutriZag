## author: Connor Doebler 


import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import RidgeCV

FEATURES = ["calories", "protein", "fat", "sodium", "carbs_estimate", "time_min_est", "n_ingredients"]
TARGET= "rating"

def train_model(df):

    df= df[df["is_rated"]]
    X= df[FEATURES].fillna(df[FEATURES].median())
    y= df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

    scaler = StandardScaler()

    X_train_scaled=scaler.fit_transform(X_train)
    X_test_scaled= scaler.transform(X_test)

    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)
    prediction= model.predict(X_test_scaled)
    rsme = mean_squared_error(y_test, prediction)**0.5
    mae = mean_absolute_error (y_test,prediction)

    average = y_train.mean()
    baseline_guess = [average]*len(y_test)
    baseline_rmse= mean_squared_error(y_test,baseline_guess)**0.5 
    baseline_mae= mean_absolute_error(y_test,baseline_guess)

    print ("Ridge Model RMSE:", round(rsme,3), "MAE: ", round(mae,3))
    print ("Baseline    RSME:", round(baseline_rmse, 3), "MAE:", round (baseline_mae,3))

    return model, scaler 


def add_pref(df, model, scaler): 
    out= df.copy()
    X=out[FEATURES].fillna(out[FEATURES].median())
    predicted= model.predict (scaler.transform (X))
    predicted = predicted.clip(1,5)
    out["pref"]= (predicted -1)/4
    return out 
