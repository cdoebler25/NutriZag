
import random
import pandas as pd
import Users
from ridge_regression import train_model, add_pref

Users.GA_FILE = "Output_Data/eval_tmp.csv"  
TARGETS = Users.MACRO_TARGETS                
MEALS = ["Breakfast", "Lunch", "Dinner"]
NUM_FRIDGES = 30


df = pd.read_json("Output_Data/cleaned_recipes.json")
df = df[df["is_rated"]]
df = df[df["n_ingredients"] >= 6]
df = df.sample(frac=1, random_state=0).reset_index(drop=True)
cut = int(len(df) * 0.8)
train = df.iloc[:cut]
test = df.iloc[cut:].reset_index(drop=True)


model, scaler = train_model(train)
test = add_pref(test, model, scaler)


test["ings"] = [frozenset(x) for x in test["ingredient_names"]]       
test["ingredient_names"] = ["|".join(x) for x in test["ingredient_names"]]
test["meal_type"] = test["title"].apply(Users.meal_type)
Users.setup(test)


def score(plan):
    errors = []
    for macro in TARGETS:
        total = plan[macro].sum()
        errors.append(abs(total - TARGETS[macro]) / TARGETS[macro])
    return sum(errors) / len(errors), plan["rating"].mean()


random.seed(0)
results = {"GA": [], "Random": [], "Top preference": []}

for i in range(NUM_FRIDGES):
    
    fridge = set()
    
    for j in range(6):
        fridge = fridge | test.iloc[random.randrange(len(test))]["ings"]
    fridge = list(fridge)

    
    have = Users.Ingredients_lines(test, fridge)

    cookable = test[test["ings"].apply(lambda s: len(s - have) <= Users.MAX_MISSING)]

    
    ok = True
    for meal in MEALS:
        if len(cookable[cookable["meal_type"] == meal]) == 0:
            ok = False

    if not ok:
        continue

   
    ga_plan = Users.recommended(test, ", ".join(fridge))
    if ga_plan is None or len(ga_plan) != 3:
        continue
    results["GA"].append(score(ga_plan))

    
    rows = []
    for meal in MEALS:

        rows.append(cookable[cookable["meal_type"] == meal].sample(1))
    results["Random"].append(score(pd.concat(rows)))

    
    rows = []
    for meal in MEALS:
        options = cookable[cookable["meal_type"] == meal]
        rows.append(options.sort_values("pref").tail(1))
    results["Top preference"].append(score(pd.concat(rows)))


print("Plans tested:", len(results["GA"]))


for name in results:
    errs = [r[0] for r in results[name]]
    ratings = [r[1] for r in results[name]]
    print(name, "| macro error:", round(sum(errs) / len(errs), 3), "| avg rating:", round(sum(ratings) / len(ratings), 3))
