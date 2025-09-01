#notewhen continous deepednent varibales are there ,its regression problem example additon of two numbers
#1 + 1 =2 here 1 and 1 are idnependent varibales and 2 is dependent varibale
#!/usr/bin/env python
# coding: utf-8

# In[183]:


# Note: When the dependent variable is continuous, it's a regression problem.
# Example: 1 + 1 = 2 → Here, 1 and 1 are independent variables (features), and 2 is the dependent variable (target).
import pandas as pd


# In[184]:


data = pd.read_csv("add.csv")


# In[185]:


data.head()


# In[186]:


import matplotlib.pyplot as plt


# In[187]:


plt.scatter(data['x'], data['sum'])


# In[188]:


plt.scatter(data['y'], data['sum'])


# store featrure matrix in X and Response in vector y

# In[189]:


X =data[['x','y']]
y = data['sum']


# In[190]:


#train test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33,random_state=42)


# In[191]:


from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)


# In[192]:


model.score(X_test, y_test)  # R^2 score


# In[193]:


model.predict(X_test)


# compare the results
# 

# In[194]:


y_pred = model.predict(X_test)


# In[195]:


y_pred


# In[196]:


y_test


# In[197]:


df = pd.DataFrame({'Actual': y_test, 'Prediction': y_pred})
df


# In[198]:


model.predict([[10,20]])


# In[199]:


#save model
import joblib
joblib.dump(model,'model_addjoblib.pkl')


# In[200]:


model = joblib.load("model_addjoblib.pkl")


# In[201]:


model.predict([[10,20]])


# In[202]:


#GUI
X =data[['x','y']]
y = data['sum']


# In[203]:


model = LinearRegression()
model.fit(X, y)


# In[204]:


model = joblib.load('model_addjoblib.pkl')
model.predict([[10,20]])


# In[205]:


#additional code GUI
import streamlit as st
import joblib
model = joblib.load('model_addjoblib.pkl')
st.title("Addition App")
def add_numbers():
    x = st.number_input("Enter first number")
    y = st.number_input("Enter second number")
    if st.button("Predict or Add"):
        result = model.predict([[x, y]])[0]
        st.write(f"the result is {result}")

    return model.predict([[x, y]])[0]

if __name__ == '__main__':
    add_numbers()


#jupyter nbconvert --to script add.ipynb this will copnvert to .py file


