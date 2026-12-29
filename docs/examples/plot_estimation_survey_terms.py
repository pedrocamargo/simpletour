# %% [raw]
# ---
# title: "Pooling surveys with terms of their own"
# description: "Take up the quirk of one of two pooled surveys with a term that stays out of the model."
# categories: [Estimation]
# order: 55
# ---

# %% [markdown]
# A [term of the estimation alone](../concepts/estimation.qmd#survey-terms) is a beta on a column of the survey. It
# takes up what belongs to the survey and not to the model, such as a difference between pooled surveys. This example
# pools two surveys [drawn from runs](estimation_survey.ipynb) of the model: half of the households from the model as it
# is, and half from a model whose walk constants are all 0.8 higher, as a later survey that records more walking.
# `sample_survey.load_changed` writes a changed copy of the coefficient files and loads it into the model with
# [`load_coefficients`](`~simpletour.DemandModel.load_coefficients`).

# %%
import pandas as pd
import sample_survey

from simpletour import estimation

root, model = sample_survey.run()


def walk_shift(shift):
    """A change of `departure_mode.yml` that adds `shift` to every walk constant"""

    def change(entries):
        for constants in entries["constants"].values():
            if "walk" in constants:
                constants["walk"] = [value + shift for value in constants["walk"]]

    return change


# %% [markdown]
# Each wave takes its households from its own run. The households table marks the later one with 1 in `wave_2024`,
# and the earlier with 0, which is what the model is to represent.

# %%
waves = []
for wave, shift in enumerate((0.0, 0.8)):
    sample_survey.load_changed(root, model, "departure_mode", walk_shift(shift))
    model.run()
    households, persons, tours = sample_survey.tables(model)
    households = households[households.household_id % 2 == wave].assign(wave_2024=wave)
    persons = persons[persons.household_id.isin(households.household_id)]
    waves.append((households, persons, tours[tours.person_id.isin(persons.person_id)]))
households, persons, tours = (pd.concat(tables, ignore_index=True) for tables in zip(*waves, strict=True))

model.load_coefficients(root / "demand_model" / "coefficients")
survey = estimation.Survey(model, households, persons, tours)

# %% [markdown]
# The later wave walks more:

# %%
of_household = households.set_index("household_id").wave_2024
wave = tours.person_id.map(persons.set_index("person_id").household_id).map(of_household).rename("wave_2024")
walked = (tours["mode"] == "walk").groupby([tours.purpose, wave]).mean().unstack()
ax = walked.plot.bar(figsize=(8, 3.8), rot=0)
_ = ax.set(title="Share of tours made on foot", xlabel="", ylabel="share")

# %% [markdown]
# ## The estimation
#
# [`survey_term`](`~simpletour.estimation.Spec.survey_term`) adds one beta on `wave_2024` to the utility of walking, for
# every purpose. Freed with it are the walk constants of each purpose, for households with cars.

# %%
data = estimation.mode_choice(survey)
spec = estimation.Spec(data)
spec.survey_term("wave_2024", "walk")
truth = {"survey.wave_2024.walk": 0.8}
generating = sample_survey.coefficients(root, "departure_mode")["constants"]
for purpose in model.settings.purposes:
    key = f"constants.{purpose}.walk"
    names = [f"walk, {purpose}, fewer cars", f"walk, {purpose}, car per adult"]
    spec.set(key, [spec[key][0], *(spec.beta(name) for name in names)])
    truth.update(zip(names, generating[purpose]["walk"][1:], strict=True))
result = estimation.estimate(data, spec)
comparison = sample_survey.compare(truth, result)
comparison.round(3)

# %% [markdown]
# The standard errors are far smaller than [a real survey's](estimation_survey.ipynb#the-survey) would be.

# %%
sample_survey.plot_errors(comparison)

# %% [markdown]
# ## What is written
#
# `write` puts the constants into the files and nothing of the survey term, so the model is that of the earlier wave:

# %%
estimated = root / "demand_model" / "estimated"
result.write(estimated)
print("wave_2024 in the files:", any("wave_2024" in path.read_text("utf-8") for path in estimated.glob("*.yml")))
