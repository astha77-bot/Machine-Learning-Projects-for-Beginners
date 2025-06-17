import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

# Load the digits dataset
digits = load_digits()

# Display the first image in grayscale
plt.matshow(digits.images[0], cmap='gray')  
plt.show()

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(digits.data, digits.target, test_size=0.2)

# Display test data for verification
print(x_test)

from sklearn.linear_model import LogisticRegression

# Initialize Logistic Regression model with a higher max_iter
model = LogisticRegression(max_iter=1000)

# Fit the model
model.fit(x_train, y_train)

# Calculate and display the model score
score = model.score(x_test, y_test)
print(f"Model Accuracy: {score:.2f}")

# Predict the label for the 67th sample
predicted_label = model.predict([digits.data[67]])
print(f"Predicted label for sample 67: {predicted_label[0]}")
