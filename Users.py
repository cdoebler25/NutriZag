import pandas as pd 
from ridge_regression import train_model, add_pref
import geneticAlgorithm as ga
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

DATA_FIlE= "Output_Data/cleaned_recipes.json"
GA_FILE="Output_Data/recipies_with_pref.csv"

BASICS= {"salt","black pepper","ground pepper", "water"}
MAX_MISSING=2 
MACRO_TARGETS={"calories":2000, "protein":150, "carbs_estimate":200, "fat":65}

BREAKFAST_WORDS = {"breakfast", "pancake", "waffle", "oatmeal", "oats", "granola", "muffin",
                   "scone", "frittata", "omelet", "omelette", "quiche", "scrambled", "hash",
                   "smoothie", "yogurt", "parfait", "bagel", "crepe", "egg", "benedict",
                   "shakshuka", "toast"}
LUNCH_WORDS = {"sandwich", "wrap", "salad", "soup", "burger", "quesadilla", "panini",
               "pita", "melt", "bowl", "chowder", "sub", "slider"}
MEAL_SHARES = {"Breakfast": 0.25, "Lunch": 0.35}  

def meal_type(title): 
    Buzz_words= [w.strip(",.()-")for w in str(title).lower().split()]
    for w in Buzz_words:
        for b in BREAKFAST_WORDS:
            if matching_words(w,b): 
                return "Breakfast"
    for w in Buzz_words:
        for l in LUNCH_WORDS: 
            if matching_words(w,l):
                return "Lunch"

    return "Dinner"

def matching_words(a,b): 
    return a == b or a + "s" == b or b + "s" == a or a + "es" == b or b + "es" == a

def line_has_item(line, item): 
    for item in item.split(): 
        found = False
        for w in line: 
            if matching_words(item, w): 
                found= True
        if not found:
            return False
    return True

def Ingredients_lines(df, user_items): 
    have= list(user_items) + list(BASICS)
    lines= set()
    for names in df["ingredient_names"]:
        for line in str(names).lower().split("|"):
            words= [w.strip("().;:,")for w in line.split()]
            for item in have: 
                if line_has_item(words,item):
                    lines.add(line.strip())
    return lines
def setup(df): 
    ga.NAME_COL="title"
    ga.ING_COL="ingredient_names"
    ga.ING_SEP="|"
    ga.RATING_COL="pref"
    ga.MACRO_COLS=["calories", "protein", "carbs_estimate", "fat"]
    ga.RATING_MAX=float(df["pref"].max())
    ga.MAX_MISSING=MAX_MISSING

def run_ga_single_meal(df, meal, user_item, targets): 
    out = df[df["meal_type"] == meal][["title", "ingredient_names", "pref"] + ga.MACRO_COLS].copy()
    out["row_id"] = out.index
    out.to_csv(GA_FILE, index=False)
    ga.MEALS = 1
    try:
        result = ga.run_ga(GA_FILE, user_item, macro_targets=targets)
    except ValueError:
        return None
    return result["recipes"]["row_id"].iloc[0]

def recommended(df, user_items):
    items = [x.strip().lower() for x in user_items.split(",") if x.strip()]
    plan_ids = []
    labels = []

    if len(items) == 0:
        for meal in ["Breakfast", "Lunch", "Dinner"]:
            group = df[df["meal_type"] == meal]
            if len(group) > 0:
                plan_ids.append(group["pref"].idxmax())
                labels.append(meal)
    else:
        pantry = Ingredients_lines(df, items)
        used = {}
        for col in MACRO_TARGETS:
            used[col] = 0
        for meal in ["Breakfast", "Lunch", "Dinner"]:
            targets = {}
            for col in MACRO_TARGETS:
                if meal == "Dinner":
                    goal = MACRO_TARGETS[col] - used[col] 
                else:
                    goal = MACRO_TARGETS[col] * MEAL_SHARES[meal]
                targets[col] = max(goal, MACRO_TARGETS[col] * 0.1)
            pick = run_ga_single_meal(df, meal, pantry, targets)
            if pick is not None:
                plan_ids.append(pick)
                labels.append(meal)
                for col in MACRO_TARGETS:
                    used[col] += df.loc[pick, col]

    if len(plan_ids) == 0:
        return None
    plan = df.loc[plan_ids].reset_index(drop=True)
    plan["meal"] = labels
    return plan
def ingredients_text(ingredients): 
    if isinstance(ingredients,list): 
        return ", ".join(ingredients)
    return str(ingredients)

def show_options(options):
    print ()
    for i in range(len(options)): 
        row= options.iloc[i]
        print(str(i + 1) + ". " + row["meal"] + ": " + str(row["title"]))
        print("Ingredients: "+ str(row["ingredient_names"]).replace("|",", "))
        if row["time_min_est"]>0:
            print("Time: " + str(int(row["time_min_est"])) + " minutes")
        else: 
            print("Time: not listed")
        print("   Calories: " + str(row["calories"])
              + "   Protein: " + str(row["protein"]) + "g"
              + "   Carbs: about " + str(row["carbs_estimate"]) + "g"
              + "   Fat: " + str(row["fat"]) + "g")
        print()


def ask_choice(count): 
    while True: 
        anwser = input("Which meal's recipe would you like to see? (1-"+str(count)+ ", or e when you're done): ")
        anwser = anwser.strip().lower()
        if anwser=="e": 
            return None
        if anwser. isdigit() and 1 <= int(anwser)<= count: 
            return int(anwser)
        print("Please type a number froma list or e. ")

def show_recipe(recipe): 
    print() 
    print("--------"+ str(recipe["title"])+"--------")
    print ("Ingredients:")
    for line in recipe["ingredients"]: 
        print("-"+line)
    print ("Directions:")
    step=1
    for text in recipe["directions"]: 
        print (" "+str(step)+ ". "+text)
        step +=1
    print()

def main(): 
    df= pd.read_json(DATA_FIlE)
    model, scaler= train_model(df)
    df= add_pref(df,model, scaler)

    df = df[df["n_ingredients"] >= 6].reset_index(drop=True)
    joined=[]
    for items in df["ingredients"]: 
        joined.append("|".join(items))
    df["ingredient_names"]=joined 
    df["meal_type"] = df["title"].apply(meal_type)
    setup(df)
    

    name= input("What is your name? ").strip()
    if name == "": 
        name="HealthyUser"
    print ("Welcome to NutriZag "+ name + "!")


    while True: 
        user_items= input( "\nEnter the list of ingredients you have available and ready to use (seperated by commas please)! \n(Or press e and exit the program)")
        if user_items.strip().lower()=="e": 
            break

        options=recommended(df, user_items)
        if options is None or len(options)==0:
            print("No recipes can be made with thos ingredients. Try again")
            continue
        show_options(options)

        while True:
            choice=ask_choice(len(options)) 
            if choice is None: 
                break
            show_recipe(options.iloc[choice-1])

        new_recipe= input("Would you like to try again with diffrent ingredietnts (y/n):")
        if new_recipe.strip().lower() != "y": 
            print(" Thank you for using NutriZag and we hope we have made you day happier and healthier")
            break 
        print(" Thank you for using NutriZag and we hope we have made you day happier and healthier")

        
if __name__ == "__main__":
    main()

