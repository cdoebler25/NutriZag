## Author: Connor Doebler


import pandas as pd

BASICS = {"salt", "pepper", "water"}   # assumed these are always available


def clean_user_input(user_input):
    items = []
    for x in user_input.split(","):
        x = x.strip().lower()
        if x != "":
            items.append(x)
    return items


def same_word(a, b):

    return a == b or a + "s" == b or b + "s" == a or a + "es" == b or b + "es" == a


def line_has_item(line_words, item):

    for item_word in item.split():
        found = False
        for w in line_words:
            if same_word(item_word, w):
                found = True
        if not found:
            return False
    return True


def coverage(recipe_ingredients, user_ingredients):
    lines = str(recipe_ingredients).lower().split(",")
    have_items = user_ingredients + list(BASICS)
    have = 0
    for line in lines:
        line_words = [w.strip("().;:") for w in line.split()]
        for item in have_items:
            if line_has_item(line_words, item):
                have += 1
                break
    return have / len(lines)


def add_coverage(df, user_ingredients):
    out = df.copy()
    out["coverage"] = [coverage(ingred, user_ingredients) for ingred in out["ingredients"]]
    return out


def get_candidates(df, user_ingredients, k, min_cov=0.5):
    with_coverage = add_coverage(df, user_ingredients)
    close_match = with_coverage[with_coverage["coverage"] >= min_cov]

    if len(close_match) < k:
        close_match = with_coverage.nlargest(k * 5, "coverage")
    return close_match


def recommended(df, typed, k=3):
    user_ingredients = clean_user_input(typed)

    if len(user_ingredients) == 0:             
        score = df.copy()
        score["coverage"] = None
        score["score"] = score["pref"]
        return score.nlargest(k, "score")

    recipe_group= get_candidates(df, user_ingredients, k).copy()
    recipe_group["score"]=0.6 * recipe_group["pref"]+0.4*recipe_group["coverage"]
    return recipe_group.nlargest(k,"score")

def baseline_random(df,typed, k=3): 
    user_ingredients= clean_user_input(typed)
    if (len(user_ingredients)==0): 
        return df.sample(k) 
    recipe_group = get_candidates(df,user_ingredients, k)
    return recipe_group.sample(min(k,len(recipe_group)), random_state=0)

def baseline_coverage_only(df,typed,k=3): 
    user_ingredients= clean_user_input(typed)

    if (len(user_ingredients)==0):
        return df.sample(k, random_state=0)

    with_coverage= add_coverage(df,user_ingredients)
    return with_coverage.nlargest(k, "coverage")


def compare(df, test_lists, k=3):
    methods = {
        "ours": recommended,
        "random": baseline_random,
        "coverage only": baseline_coverage_only,
    }
    results =[] 

    for name, methods in methods.items(): 
        all_ratings= []
        all_coverages =[]

        for typed in test_lists: 
            recs = methods(df, typed, k)

            all_ratings.append(recs["rating"].mean())
            user_ingredients= clean_user_input(typed)
            if len(user_ingredients)>0: 
                total = 0
                for ingred in recs["ingredients"]: 
                    total += coverage(ingred, user_ingredients)
                all_coverages.append(total/len(recs))
        avg_rating = sum(all_ratings)/len(all_ratings) 
        if len(all_coverages)>0: 
            avg_coverages= sum (all_coverages)/len(all_coverages)
        else: 
            avg_coverages= None 

        results.append({"method":name, "avg_rating":avg_rating, "avg_coverage":avg_coverages})
    return pd.DataFrame(results)

    