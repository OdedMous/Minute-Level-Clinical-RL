import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt

import config
from agents import DDQNAgent, RandomAgent, ZeroDoseAgent, MaxDoseAgent, SLAgent


def get_actions_from_action(actions_lst, actions_map_rev):

    action_vaso = [actions_map_rev[actions_lst[i]][0] for i in range(len(actions_lst))]
    action_iv_fluid = [actions_map_rev[actions_lst[i]][1] for i in range(len(actions_lst))]

    return action_vaso, action_iv_fluid


def get_amount_by_action(actions_lst, action_to_optimal_dose):
    return [action_to_optimal_dose[actions_lst[i]] for i in range(len(actions_lst))]


def get_test_results(AI_AGENT, test_ReplayBuffer, test_params,
                     bins_vaso, bins_iv, action_vaso_to_optimal_dose, action_iv_fluids_to_optimal_dose,
                     age_bins, age_labels, outcome_var):

    num_actions_vaso = len(bins_vaso)
    num_actions_iv = len(bins_iv)

    action_combinations = [(i, j) for i in range(num_actions_vaso) for j in range(num_actions_iv)]
    actions_map = {combo: index for index, combo in enumerate(action_combinations)}
    actions_map_rev = {index: combo for index, combo in enumerate(action_combinations)}

    test_results = {

        "dones": [],

        "physician_actions": [],
        "physician_action_vaso": [],
        "physician_action_iv_fluid": [],
        "physician_amount_vaso": [],
        "physician_amount_iv_fluids": [],

        "q_values": [],
        "all_q_values": [],
        "next_q_values": [],
        "probs": [],  # This is the actions probabilities
        "ai_actions": [],
        "ai_action_vaso": [],
        "ai_action_iv_fluid": [],
        "ai_amount_vaso": [],
        "ai_amount_iv_fluids": [],

        "embeddings": [],

        "survival_indicator": [],
        "age_group": [],
        "SOFA": [],
        "timestep_1min": [],

        "patient_id": []

    }

    with torch.no_grad():

        for i, batch in tqdm(enumerate(test_ReplayBuffer), desc="Processed batches test results",
                             total=int(len(test_ReplayBuffer) / test_params["BATCH_SIZE"])):

            s, physician_actions, next_s, _, dones, org_vars = batch

            # Meta-data
            test_results["survival_indicator"] += list(org_vars[outcome_var])
            test_results["age_group"] += pd.cut(list(org_vars["AgeOnAdmission"]), bins=age_bins, labels=age_labels,
                                                right=False)
            test_results["patient_id"] += list(org_vars["CaseID"])
            test_results["dones"] += list(dones)
            test_results["SOFA"] += list(org_vars["SOFA"])
            test_results["timestep_1min"] += list(org_vars["timestep_1min"])

            # Doctors
            physician_action_vaso, physician_action_iv_fluid = get_actions_from_action(physician_actions,
                                                                                       actions_map_rev)

            test_results["physician_actions"] += list(physician_actions)
            test_results["physician_action_vaso"] += physician_action_vaso
            test_results["physician_action_iv_fluid"] += physician_action_iv_fluid
            test_results["physician_amount_vaso"] += list(org_vars["amount_vaso"])
            test_results["physician_amount_iv_fluids"] += list(org_vars["amount_iv_fluids"])

            # AI
            output = AI_AGENT.inference(s)

            if isinstance(AI_AGENT, DDQNAgent):
                ai_actions = output["action"]
                q_values = output["q_value"]
                all_q_values = output["all_q_values"]
                probs = output["probs"]
                embeddings = output["embedding"]

                test_results["q_values"] += list(q_values)
                test_results["all_q_values"] += list(all_q_values)
                test_results["embeddings"] += list(embeddings)

                # next_s = torch.tensor(next_s, dtype=torch.float32).to(DEVICE)
                next_q_values = AI_AGENT.inference(next_s)["q_value"]
                test_results["next_q_values"] += list(next_q_values)

            if isinstance(AI_AGENT, RandomAgent) or isinstance(AI_AGENT, ZeroDoseAgent) or isinstance(AI_AGENT,
                                                                                                      MaxDoseAgent) or isinstance(
                    AI_AGENT, SLAgent):
                ai_actions = output["action"]
                probs = output["probs"]

                # we put zeros cuz these agents doesnt have q values
                test_results["all_q_values"] += list(np.zeros((len(ai_actions), config.ACTION_DIM)))  # $$$$$$$$$

            test_results["ai_actions"] += list(ai_actions)
            test_results["probs"] += list(probs)

            ai_action_vaso, ai_action_iv_fluid = get_actions_from_action(ai_actions, actions_map_rev)

            test_results["ai_action_vaso"] += ai_action_vaso
            test_results["ai_action_iv_fluid"] += ai_action_iv_fluid

            test_results["ai_amount_vaso"] += get_amount_by_action(ai_action_vaso, action_vaso_to_optimal_dose)
            test_results["ai_amount_iv_fluids"] += get_amount_by_action(ai_action_iv_fluid,
                                                                        action_iv_fluids_to_optimal_dose)



    # convert all lists in res to numpy array
    for key in test_results.keys():
        test_results[key] = np.array(test_results[key])

    return test_results


# ----------------------------------------------------------------------------------------------------


def plot_action_distribution(action_vaso_lst, action_iv_fluid_lst, bins_vaso, bins_iv, title, color_scale):

    num_actions_vaso = len(bins_vaso)
    num_actions_iv = len(bins_iv)

    frequency_table = np.zeros((num_actions_vaso, num_actions_iv), dtype=int)
    for i in range(len(action_vaso_lst)):
        x = action_vaso_lst[i]
        y = action_iv_fluid_lst[i]
        frequency_table[x , y] += 1

    frequency_table = frequency_table.T

    frequency_table = frequency_table*100 / np.sum(frequency_table)

    # Plot
    ax = sns.heatmap(frequency_table,
                     cmap=sns.color_palette(color_scale, as_cmap=True),
                     linewidths=0.5,
                     annot=True,  # Annotate cells with numeric values
                     fmt=".1f",
                     cbar_kws={'format': '%.0f%%', 'label': 'Action Distribution (%)'},
                      vmin=-4, vmax=30)

    # Customize colorbar to hide bins
    colorbar = ax.collections[0].colorbar
    colorbar.set_ticks([])  # Hide ticks
    colorbar.ax.set_yticklabels([])  # Hide tick labels

    ax.invert_yaxis() # make the y axis 0 from buttom to top, and not from top to buttom
    ax.set_title(title)
    plt.xlabel("Vasopressor Dose")
    plt.ylabel("IV Fluids Dose")
    plt.show()

    return frequency_table



def plot_all_action_distribution(test_results, bins_vaso, bins_iv):
    # Survived
    physician_matrix_survived = plot_action_distribution(test_results["physician_action_vaso"][test_results["survival_indicator"]==1],
      test_results["physician_action_iv_fluid"][test_results["survival_indicator"]==1],
      bins_vaso, bins_iv, "Clinician Policy - Survived Patients", color_scale="PuBu") # YlGn

    ai_matrix_survived = plot_action_distribution(test_results["ai_action_vaso"][test_results["survival_indicator"]==1],
      test_results["ai_action_iv_fluid"][test_results["survival_indicator"]==1],
      bins_vaso, bins_iv, "AI Policy - Survived Patients", color_scale="PuBu") # YlGn



    # Expired
    physician_matrix_expired = plot_action_distribution(test_results["physician_action_vaso"][test_results["survival_indicator"]==0],
      test_results["physician_action_iv_fluid"][test_results["survival_indicator"]==0],
      bins_vaso, bins_iv, "Clinician Policy - Expired Patients", color_scale="PuRd") # "YlOrBr"


    ai_matrix_expired = plot_action_distribution(test_results["ai_action_vaso"][test_results["survival_indicator"]==0],
      test_results["ai_action_iv_fluid"][test_results["survival_indicator"]==0],
      bins_vaso, bins_iv, "AI Policy - Expired Patients", color_scale="PuRd") # "YlOrBr"


    return physician_matrix_survived, ai_matrix_survived, physician_matrix_expired, ai_matrix_expired


def plot_action_dist_per_sofa(test_results, test_data, bins_vaso, bins_iv, sofa_groups):

        sofa_colors = ["YlGn", "YlOrBr", "YlOrRd"]
        sofa_colors = ["Greens", "Oranges", "Reds"]
        # iterate over sofa_group, sofa_range and index
        for i, (sofa_group, sofa_range) in enumerate(sofa_groups.items()):
            # Filter data based on age and SOFA score
            mask = (test_results["SOFA"] >= sofa_range[0]) & (test_results["SOFA"] <= sofa_range[1])
            print(sum(mask))

            # Physician
            mat1 = plot_action_distribution(test_results["physician_action_vaso"][mask],
                                      test_results["physician_action_iv_fluid"][mask],
                                      bins_vaso, bins_iv,
                                      f"Clinician Policy ({sofa_group})", color_scale=sofa_colors[i]) # "PuBu"

            # AI
            mat2 = plot_action_distribution(test_results["ai_action_vaso"][mask],
                                      test_results["ai_action_iv_fluid"][mask],
                                      bins_vaso, bins_iv,
                                      f"AI Policy ({sofa_group})", color_scale=sofa_colors[i]) # "PuRd"





