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
MIN_MATCHED = 5 # need to match on 5 ingredients minimum 

# fitness weights 
W_MACRO = 0.6
W_RATING = 0.3
W_USAGE = 0.25 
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
    pantry = sorted({i.strip().lower() for i in user_ingredients if i.strip()})
    pantry_set = set(pantry)
    missing = df["_ings"].apply(lambda ings: len(ings - pantry_set))
    matched = df["_ings"].apply(lambda ings: len(ings & pantry_set))
    df = df.assign(_missing=missing, _matched = matched, _missing_frac=missing / df["_ings"].apply(len).clip(lower=1))
    min_matched = min(MIN_MATCHED, len(pantry))
    keep = (df["_missing"] <= MAX_MISSING) & (df["_ings"].apply(len).clip(lower=1))
    return df[keep].reset_index(drop=True), pantry

def usage_matrix(recipes, pantry):
    return np.array([[p in ings for p in pantry] for ings in recipes["_ings"]], dtype=bool)

def fitness_function(population, macros, ratings, missing_frac, uses, targets):
    totals = macros[population].sum(axis=1)
    macro_err = np.mean(np.abs(totals - targets) / targets, axis=1)
    macro_score = 1.0 / (1.0 +macro_err)
    rating_score = ratings[population].mean(axis=1) / RATING_MAX
    usage_score = uses[population].any(axis=1).mean(axis=1)
    pantry_score = 1.0 - missing_frac[population].mean(axis = 1)
    return W_MACRO * macro_score + W_RATING * rating_score + W_RATING * usage_score + W_PANTRY * pantry_score


def tournament_selection(pop, fitness, rng, k=TOURNAMENT_K):
    selected = []
    for _ in range(len(pop)):
        idx = rng.choice(len(pop), k, replace=False)
        selected.append(pop[idx[np.argmax(fitness[idx])]])
    return np.array(selected)

def set_crossover(p1, p2, rng): 
    pool = np.union1d(p1,p2)
    return rng.choice(pool, MEALS, replace=False), rng.choice(pool, MEALS, replace=False)

def mutate(x, n_recipies, rng): 
    x= x.copy()
    for i in range(MEALS):
        if rng.random() < MUTATION_PROB:
            options = np.setdiff1d(np.arange(n_recipies), x)
            if len(options):
                x[i] = rng.choice(options)
    return x

def run_ga(csv_path, user_ingredients, macro_targets=None, seed=42):
    rng = np.random.default_rng(seed)
    targets_dict = macro_targets or DEFAULT_MACRO_TARGETS
    targets = np.array([float(targets_dict[c]) for c in MACRO_COLS])

    recipes, pantry = filter_cookable(load_recipes(csv_path), user_ingredients)
    n = len(recipes)
    if n == 0:
        raise ValueError("No recipes can made with given ingredients, we suggest finding some new ones.")
    
    if n <= MEALS:
        return {"recipes": recipes, "fitness": None, "best_history": [], "mean_history": []}
    
    macros = recipes[MACRO_COLS].to_numpy(dtype=float)
    ratings = recipes[RATING_COL].to_numpy(dtype=float)
    missing_frac = recipes["_missing_frac"].to_numpy(dtype=float)
    uses = usage_matrix(recipes, pantry)
    score = lambda pop: fitness_function(pop, macros, ratings, missing_frac, uses, targets)

    population = np.array([rng.choice(n, MEALS, replace=False) for _ in range(POP_SIZE)])

    best_history, mean_history = [], []
    for _ in range(GENERATIONS): 
        fitness = fitness_function(population, macros, ratings, missing_frac, uses, targets)
        best_history.append(np.max(fitness))
        mean_history.append(np.mean(fitness))

        elites = population[np.argsort(fitness)[-ELITE:]]
        parents = tournament_selection(population, fitness, rng)
        rng.shuffle(parents)

        offspring = list(elites)
        for i in range(0, POP_SIZE - 1, 2):
            if rng.random() < CROSSOVER_PROB:
                c1, c2 = set_crossover(parents[i], parents[i+1], rng)
            else:
                ci, c2 = parents[i], parents[i+ 1]
            offspring.extend([mutate(c1, n, rng), mutate(c2, n, rng)])
        population = np.array(offspring[:POP_SIZE])

    fitness = score(population)
    best = population[np.argmax(fitness)]
    plan = recipes.iloc[best]. drop(columns=["_ings"])
    used = [p for j, p in enumerate(pantry) if uses[best, j].any()]
    return {
        "recipes": plan, 
        "ingredients_used": used,
        "ingredients_unused": [ p for p in pantry if p not in used],
        "totals": dict(zip(MACRO_COLS, macros[best].sum(axis=0))),
        "fitness": float(np.max(fitness)),
        "best_history": best_history,
        "mean_history": mean_history,
    }