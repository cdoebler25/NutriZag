NutriZag
Type the ingredients you have, and NutriZag suggests breakfast, lunch and dinner that get close to daily nutrition targets (2000 calories, 150 g protein, 200 g carbs, 65 g fat).
Ridge regression predicts how well a recipe will be rated.
Genetic algorithm picks the meals, using the macro targets, the predicted rating and the ingredients you have.
Files
Users.py runs the program
Geneticalgorithm.py the genetic algorithm
Ridge_regression.py 
 the rating model
compare_simple.py: the experiment
cleaning.ipynb: data cleaning
Output_Data/cleaned_recipes.json: the cleaned recipes
Install
Python 3.9 or newer, then:
pip3 install pandas numpy scikit-learn

Import all installed libraries

Run the program
python3 Users.py

Type your ingredients separated by commas. Type e to quit.
Reproduce the experiment
python3 evaluation.py

This compares the genetic algorithm with two baselines (random recipes, and highest predicted rating) on 30 simulated user inputs, and prints the average macro error and rating for each. It takes about a minute. The GA's macro error should be about 0.27, against about 0.60 for the baselines. Exact numbers vary a little.
Running python3 Users.py also prints the ridge model's error compared with a baseline that always guesses the average rating (RMSE 0.649 vs 0.653).
Random seeds are fixed, so results are repeatable.

