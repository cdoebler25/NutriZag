import numpy as np
import pandas as pd

NAME_COL = "name"
ING_COL = "ingredients"
RATING_COL = "rating"
MACRO_COLS = ["calories", "protein", "carbs", "fat"]
ING_SEP = ";"
RATING_MAX = 5.0


# parameters for the ga 
POP_SIZE = 40
GENERATIONS = 100
CROSSOVER_PROB = 0.9 
MUTATION_PROB = 0.2
TOURNAMENT_K = 3
ELITE = 2 

MEALS = 3   #how many the meals returned
MAX_MISSING = 0  #cannot be missing any ingredients 

# fitness weights 
W_MACRO = 0.6
W_RATING = 0.3
W_PANTRY = 0.1

DEFAULT_MACRO_TARGETS = {"calories": 2000, "protein": 150, "carbs": 200, "fat": 65}


def load_recipes(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=[NAME_COL, ING_COL, RATING_COL] + MACRO_COLS).reset_index(drop = True)
    df["_ings"] = df[ING_COL].apply(
        lambda s: frozenset(i.strip().lower() for i in str(s).split(ING_SEP) if i.strip())
    )
    return df

def filter_cookable(df, user_ingredients):
    pantry = {i.strip().lower() for i in user_ingredients}
    missing = df["_ings"].apply(lambda ings: len(ings - pantry))
    df = df.assign(_missing=missing, _missing_frac=missing / df["_ings"].apply(len).clip(lower=1))
    return df[df["_missing"] <= MAX_MISSING].reset_index(drop=True)

def fitness_function(population, macros, ratings, missing_frac, targets):
    totals = macros[population].sum(axis=1)
    macro_err = np.mean(np.abs(totals - targets) / targets, axis=1)
    macro_score = 1.0 / (1.0 +macro_err)
    rating_score = ratings[population].mean(axis=1) / RATING_MAX
    pantry_score = 1.0 - missing_frac[population].mean(axis = 1)
    return W_MACRO * macro_score + W_RATING * rating_score + W_PANTRY * pantry_score


def tournament_selection(pop, fitness, range, k=TOURNAMENT_K):
    selected = []
    for _ in range(len(pop)):
        idx = range.choice(len(pop), k, replace=False)
        selected.append(pop[idx[np.argmax(fitness[idx])]])
    return np.array(selected)

def set_crossover(p1, p2, range): 
    pool = np.union1d(p1,p2)
    return range.choice(pool, MEALS, replace=False), range.choice(pool, MEALS, replace=False)

def mutate(x, n_recipies, range): 
    x= x.copy()
    for i in range(MEALS):
        if range.random() < MUTATION_PROB:
            options = np.setdiff1d(np.arange(n_recipies), x)
            if len(options):
                x[i] = range.choice(options)
    return x

def run_ga(csv_path, user_ingredients, macro_targets=None, seed=42):
    range = np.random.default_rng(seed)
    targets_dict = macro_targets or DEFAULT_MACRO_TARGETS
    targets = np.array([float(targets_dict[c]) for c in MACRO_COLS])

    recipes = filter_cookable(load_recipes(csv_path), user_ingredients)
    n = len(recipes)
    if n == 0:
        raise ValueError("No recipes can made with given ingredients, we suggest finding some new ones.")
    
    if n <= MEALS:
        return {"recipes": recipes, "fitness": None, "best_history": [], "mean_history": []}
    
    macros = recipes[MACRO_COLS].to_numpy(dtype=float)
    ratings = recipes[RATING_COL].to_numpy(dtype=float)
    missing_frac = recipes["_missing_frac"].to_numpy(dtype=float)

    population = np.array([range.choice(n, MEALS, replace=False) for _ in range(POP_SIZE)])

    best_history, mean_history = [], []
    for _ in range(GENERATIONS): 
        fitness = fitness_function(population, macros, ratings, missing_frac, targets)
        best_history.append(np.max(fitness))
        mean_history.append(np.mean(fitness))

        elites = population[np.argsort(fitness)[-ELITE:]]
        parents = tournament_selection(population, fitness, range)
        range.shuffle(parents)

        offspring = list(elites)
        for i in range(0, POP_SIZE - 1, 2):
            if range.random() < CROSSOVER_PROB:
                c1, c2 = set_crossover(parents[i], parents[i+1], range)
            else:
                ci, c2 = parents[i], parents[i+ 1]
            offspring.extend([mutate(c1, n, range), mutate(c2, n, range)])
        population = np.array(offspring[:POP_SIZE])

    fitness = fitness_function(population, macros, ratings, missing_frac, targets)
    best = population[np.argmax(fitness)]
    plan = recipes.iloc[best]. drop(columns=["_ings"])
    return {
        "recipes": plan, 
        "totals": dict(zip(MACRO_COLS, macros[best].sum(axis=0))),
        "fitness": float(np.max(fitness)),
        "best_history": best_history,
        "mean_history": mean_history,
    }