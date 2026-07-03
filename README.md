# Smartphone-Price-Calculator-Project

Blockbuster Evolution Project
Coding
Iris 3D Mapper Project
Coding
Smartphone Price Calculator Project
Coding
Titanic Survival Lens Project
Coding

Run
Submit
Prev
Next
Smartphone Price Calculator Project
Is that ₹50,000 phone actually worth it?

Hey Innovators! Welcome to Project 3: Smartphone Price Calculator Project! 📊📱

Chef is building a pricing system that can analyze smartphone specifications and estimate a fair market price using data analysis and mathematical techniques.

❓The Big Question: Why Predict Price?
The dataset lists the Market Price (Selling Price), but we aim to calculate the Fair Price (Hardware Worth).

Value Check:
Fair Price > Market Price = Great Deal!
Fair Price < Market Price = Overpriced!
Tech Score: Convert raw specs (RAM, Battery) into a single objective "Quality Score".
Future Simulation: Estimate prices for hypothetical configurations (e.g., 12GB RAM + 512GB Storage).
Your task is to use NumPy and Pandas to perform feature analysis, scoring, normalization, and price estimation.

What’s Already Provided
You are given a single file: main.py

All required function names are already defined.
The program flow is already set up.
You only need to complete the missing logic using the NumPy and Pandas Libraries.
Do NOT change function names or print statements.
Dataset
In this Project, you will work with a CSV file named: smartphones.csv

This dataset contains smartphone specifications along with their market prices.
Columns:
ram_capacity → RAM size in GB
internal_memory → Internal storage in GB
battery_capacity → Battery capacity in mAh
primary_camera_rear → Rear camera megapixels
rating → User rating
price → Market price of the smartphone (₹)
Dataset Preview (First 5 rows):
ram_capacity,internal_memory,battery_capacity,primary_camera_rear,rating,price
12.0,256.0,5000.0,50.0,89.0,54999
6.0,128.0,5000.0,64.0,81.0,19989
4.0,64.0,5000.0,50.0,75.0,16499
6.0,128.0,5000.0,50.0,81.0,14999
6.0,128.0,5000.0,108.0,82.0,24999
Tasks
Data Loading
Inside load_dataset(filepath):
Read the CSV file using Pandas.
Return the DataFrame (code already written).
Docs: pandas.read_csv()
Feature Extraction
Inside split_features_target(df):
We need to separate the Specs (X) from the Price (y).
Step 1: Create X by selecting these exact 5 columns (in this order):
"ram_capacity", "internal_memory", "battery_capacity", "primary_camera_rear", "rating".
Step 2: Create y by selecting the "price" column.
Step 3: Convert both X and y into NumPy arrays.
Why? NumPy matrices are faster for mathematical operations than Pandas DataFrames.
Docs: pandas.DataFrame.values (Converting to NumPy) | Pandas Indexing and Selecting Data
Feature Preprocessing
Inside preprocess_features(X):
Problem: Battery values (e.g., 5000) are huge compared to RAM (e.g., 8). If we do math on raw numbers, the Battery column will dominate the results.
Fix:
Create a copy of X (Code provided).
Scale down the Battery column (Index 2) by dividing it by 100.
Example: 5000 becomes 50. 4500 becomes 45.
Docs: NumPy Indexing and Slicing Arrays
Market Range Analysis
Inside detect_price_outliers(prices):
Chef wants to know the "typical" price range, ignoring the super-cheap and super-expensive extremes.
Calculate and return two values:
The 5th Percentile (Low end).
The 95th Percentile (High end).
Docs: numpy.percentile Documentation
The "Tech Score" (Matrix Multiplication)
Inside calculate_weighted_score(X_scaled):
We want to assign a single "Quality Score" to every phone based on its specs.
The Weights: (code provided)
RAM: 25% (0.25)
Storage: 20% (0.20)
Battery: 25% (0.25)
Camera: 20% (0.20)
Rating: 10% (0.10)
Perform a Dot Product between the X_scaled matrix and the weights array.
Docs: numpy.dot (Matrix Multiplication / Dot Product)
Normalization (The Sigmoid Function)
Inside sigmoid_normalization(scores):
Raw scores are hard to compare. We want to squash them into a 0 to 1 rating (where 1 is perfect).
Step 1: Center the data. Subtract the mean of the scores from every score (code provided).
Step 2: Apply the Sigmoid formula:
Sigmoid
(
z
)
=
1
1
+
e
−
z
Sigmoid(z)= 
1+e 
−z
 
1
​
 
where z = centered_scores / 10
Docs: numpy.exp (Exponential Function) | numpy.mean
Fair Price Prediction (The Normal Equation)
Inside estimate_fair_price(X_scaled, y):
Now, use Linear Algebra to find the "Fair Price" for any phone specs.
The Formula (Normal Equation):
θ
=
(
X
T
X
)
−
1
X
T
y
θ=(X 
T
 X) 
−1
 X 
T
 y
Implementation Steps:
Add Bias: Create a column of 1s and stack it next to X_scaled (so the model has a baseline price), code is already written in main.py file.
Transpose: Calculate 
X
T
X 
T
 .
Matrix Multiply: Calculate 
X
T
⋅
X
X 
T
 ⋅X.
Invert: Calculate the inverse of that result using np.linalg.pinv() (Pseudo-Inverse is safer than standard Inverse).
Calculate Theta (
θ
θ): Multiply the Inverse by 
X
T
X 
T
 , then by 
y
y.
Predict: Finally, multiply your Bias-Matrix by 
θ
θ to get the predicted prices.
Docs: numpy.hstack (Stacking Arrays horizontally) | numpy.transpose (Matrix Transpose) | numpy.linalg.pinv (Pseudo-Inverse)
Price Simulation (Meshgrid)
Inside simulate_price_grid(df):
Chef wants a "Cheat Sheet" showing prices for different RAM and Storage combos.
Step 1: Calculate the "Price per GB" for RAM and Storage using np.polyfit(column, price, 1). Take the first value (slope).
Step 2: Create two grids using np.meshgrid() (code provided):
RAM Options: [4, 6, 8, 12]
Storage Options: [64, 128, 256, 512]
Step 3: Calculate the matrix using this formula:
Price
=
5000
+
(
RAM
×
RAM_Rate
)
+
(
Storage
×
Storage_Rate
)
Price=5000+(RAM×RAM_Rate)+(Storage×Storage_Rate)
Docs: numpy.polyfit (Least squares polynomial fit) | numpy.meshgrid (Coordinate Matrices from Vectors)
Expected Output:
1. Data Successfully Loaded: 869 smartphones found.
   Features Processed & Scaled. Shape: (869, 5)

3. Typical Market Price Range: ₹8393 - ₹75995

4. Weighted Hardware Scores (Raw Sum):
[85.6 60.5 43.8 57.7 69.4]

5. Normalized Spec Ratings (0-1 Scale):
[0.94 0.54 0.18 0.47 0.74]

6. Estimated Fair Prices (Linear Model):
[55031 27689 15018 29996 21380]

7. Theoretical Price Matrix (RAM vs Storage):
[[ 33250  41426  49603  65956]
 [ 45146  53323  61500  77853]
 [ 68940  77116  85293 101646]
 [116526 124703 132880 149233]]


