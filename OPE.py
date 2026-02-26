
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from scipy.spatial.distance import cdist
from tqdm import tqdm
import random
import config

from agents import ZeroDoseAgent, MaxDoseAgent, RandomAgent
from experiment_functions import get_test_results

def bootstrap_empirical_average_return(test_results, test_ReplayBuffer, gamma=0.99, B=10, sample_size=200):
    """
    Compute the empirical average return under the observed physicians' policy.

    Args:
        test_results (dict): Test results containing patient IDs.
        test_ReplayBuffer: Replay buffer containing rewards for trajectories.
        gamma (float): Discount factor for computing returns.

    Returns:
        avg_return (float): The empirical average return under the physicians' policy.
        returns_by_patient (dict): Returns for each patient.
    """
    patient_ids = test_results['patient_id']
    rewards_table = test_ReplayBuffer.get_rewards_table().to_numpy()

    # Group data by patient
    unique_patient_ids = np.unique(patient_ids)
    samples_return = []

    for i in tqdm(range(B), desc="Bootstrap sample"):
        returns_by_patient = {}
        sample_patient_ids = np.random.choice(unique_patient_ids, size=sample_size, replace=False)
        for patient in sample_patient_ids:
            indices = np.where(patient_ids == patient)[0]
            rewards = rewards_table[indices]

            # Correct discounted return calculation
            discounted_return = 0.0
            for t, reward in enumerate(rewards):
                discounted_return += reward * (gamma ** t)

            returns_by_patient[patient] = discounted_return

        # Compute the mean return across all patients
        avg_return = np.mean(list(returns_by_patient.values()))
        samples_return.append(avg_return)

    return samples_return


def empirical_average_return(test_results, test_ReplayBuffer, gamma=0.99):
    """
    Compute the empirical average return under the observed physicians' policy.

    Args:
        test_results (dict): Test results containing patient IDs.
        test_ReplayBuffer: Replay buffer containing rewards for trajectories.
        gamma (float): Discount factor for computing returns.

    Returns:
        avg_return (float): The empirical average return under the physicians' policy.
        returns_by_patient (dict): Returns for each patient.
    """
    patient_ids = test_results['patient_id']
    rewards_table = test_ReplayBuffer.get_rewards_table().to_numpy()

    # Group data by patient
    unique_patient_ids = np.unique(patient_ids)
    returns_by_patient = {}

    for patient in tqdm(unique_patient_ids):
        indices = np.where(patient_ids == patient)[0]
        rewards = rewards_table[indices]

        # Correct discounted return calculation
        discounted_return = 0.0
        for t, reward in enumerate(rewards):
            discounted_return += reward * (gamma ** t)

        returns_by_patient[patient] = discounted_return

    # Compute the mean return across all patients
    avg_return = np.mean(list(returns_by_patient.values()))

    return avg_return, returns_by_patient




def precompute_cluster_distributions(train_states, train_actions, num_actions,  n_clusters):
    """
    Precompute clusters and their corresponding action distributions.

    Args:
        train_states (np.ndarray): Training states (shape: [num_samples, state_dim]).
        train_actions (np.ndarray): Actions taken for each training state (shape: [num_samples]).
        n_clusters (int): Number of clusters.

    Returns:
        centroids (np.ndarray): Cluster centroids (shape: [n_clusters, state_dim]).
        cluster_action_distributions (dict): Action distributions for each cluster.
    """
    # Cluster the training states
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=1024, max_iter=300)
    cluster_labels = kmeans.fit_predict(train_states)
    centroids = kmeans.cluster_centers_

    # Compute action distributions for each cluster
    cluster_action_distributions = {}
    for cluster_id in range(n_clusters):
        cluster_indices = np.where(cluster_labels == cluster_id)[0]
        cluster_actions = train_actions[cluster_indices]
        unique_actions, action_counts = np.unique(cluster_actions, return_counts=True)
        action_distribution = np.zeros(num_actions)  # Assuming actions are 0-indexed
        action_distribution[unique_actions] = action_counts / np.sum(action_counts)
        cluster_action_distributions[cluster_id] = action_distribution



    return centroids, cluster_action_distributions, cluster_labels



def calc_trajectories(test_results, test_ReplayBuffer, b_policy, random_sampling=False, sample_size=200, test_results_sarsa=None):
    """
    """
    # Extract data
    patient_ids = test_results['patient_id']
    all_q_values = test_results['all_q_values']
   # next_q_values = test_results['next_q_values']
    probs = test_results['probs']
   # dones = test_results['dones']

    states_table = test_ReplayBuffer.get_states_table().to_numpy()
    action_table = test_ReplayBuffer.get_action_table().to_numpy()
    rewards_table = test_ReplayBuffer.get_rewards_table().to_numpy()

    if test_results_sarsa is not None:
        sarsa_q_values = test_results_sarsa['all_q_values']
    else:
        sarsa_q_values = np.zeros(len(patient_ids)) # dummy variable


    # Group data by patient

    unique_patient_ids = np.unique(patient_ids)

    trajectories = []
    for patient in unique_patient_ids:
        indices = np.where(patient_ids == patient)[0]

        # Create the trajectory for the patient
        trajectory = [
            (states_table[idx], action_table[idx], rewards_table[idx], probs[idx], b_policy[idx], all_q_values[idx], sarsa_q_values[idx]) # all_q_values[idx]  next_q_values[idx], dones[idx]
            for idx in indices
        ]


        trajectories.append(trajectory)

    if random_sampling:
          trajectories = random.sample(trajectories, sample_size)

    return trajectories

def calc_behavior_policy_for_single_state(state, centroids, cluster_action_distributions, important_features_indices=None):
    """
    Calculate the behavior policy for a given state using precomputed clusters.

    Args:
        state (np.ndarray): The state for which the behavior policy is calculated (shape: [state_dim]).
        centroids (np.ndarray): Cluster centroids (shape: [n_clusters, state_dim]).
        cluster_action_distributions (dict): Precomputed action distributions for each cluster.

    Returns:
        behavior_policy (np.ndarray): The probability distribution over actions (shape: [num_actions]).
    """
    # Find the nearest cluster centroid
    feature_weights = np.ones(len(state))
    if important_features_indices is not None:
       feature_weights[important_features_indices] = 2
    distances = cdist([state], centroids, metric="euclidean", w=feature_weights)[0]
    nearest_cluster = np.argmin(distances)

    # Return the precomputed action distribution for the nearest cluster
    return cluster_action_distributions[nearest_cluster], nearest_cluster


def calculate_behavior_policy(test_states, train_centroids, train_cluster_action_distributions, important_features_indices=None):

    chosen_clusters = []
    b_policy = []
    for state in tqdm(test_states, desc="Calculate behavior_policy"):
         b_probs, nearest_cluster = calc_behavior_policy_for_single_state(state, train_centroids, train_cluster_action_distributions, important_features_indices)
         b_policy.append(b_probs)
         chosen_clusters.append(nearest_cluster)

    return b_policy, chosen_clusters



def calculate_importance_weights(trajectories):
    """
    Calculate importance weights with time-dependent truncation (W <= 1.438^H).
    """
    num_trajs = len(trajectories)
    max_length = max(len(traj) for traj in trajectories)

    # Use log-space for internal calculations to prevent underflow to zero
    log_rho_table = np.full((num_trajs, max_length), -np.inf)

    EPSILON = 1e-30
    TRUNC_BASE = 1.438  # The base for truncation: 1.438^H

    for j, trajectory in enumerate(trajectories):
        actions = np.array([step[1] for step in trajectory])
        pi_e_probs = np.array([step[3] for step in trajectory])
        pi_b_probs = np.array([step[4] for step in trajectory])


        T = len(actions)

        # Extract probabilities for the chosen actions
        pi_b = pi_b_probs[np.arange(T), actions]
        pi_e = pi_e_probs[np.arange(T), actions]

        step_log_ratios = np.log(pi_e + EPSILON) - np.log(pi_b + EPSILON)
        cum_log_ratios = np.cumsum(step_log_ratios)

        h_indices = np.arange(1, T + 1)
        log_caps = h_indices * np.log(TRUNC_BASE)
        truncated_log_ratios = np.minimum(cum_log_ratios, log_caps)

        log_rho_table[j, :T] =  truncated_log_ratios


    max_log_each_step = np.max(log_rho_table, axis=0, keepdims=True)
    max_log_each_step[~np.isfinite(max_log_each_step)] = 0.0
    rho_table = np.exp(log_rho_table - max_log_each_step)

    denominator = np.sum(rho_table, axis=0, keepdims=True)

    importance_weights = np.divide(
        rho_table,
        denominator,
        out=np.zeros_like(rho_table),
        where=(denominator > EPSILON)
    )

    return importance_weights, rho_table

def stepWIS_estimator(trajectories, discount_factor=0.99):
    """
    Calculate the Weighted Importance Sampling (WIS) return using the provided formula.

    Args:
        trajectories (list): List of patient trajectories, where each trajectory is a list of tuples.
        centroids (np.ndarray): Cluster centroids for the behavior policy.
        cluster_action_distributions (dict): Precomputed action distributions for each cluster.
        discount_factor (float): Discount factor (gamma) for rewards.

    Returns:
        float: The WIS estimate of the return (scalar value).
    """
    # Calculate ρ values and importance weights
    importance_weights, rho_table = calculate_importance_weights(trajectories)

    # Initialize total WIS return
    total_wis_return = 0.0

    # Iterate through each trajectory
    for i in range(len(trajectories)):
        # Current trajectory and its corresponding importance weight
        trajectory = trajectories[i]
        weights = importance_weights[i]

        # Initialize return for this trajectory
        trajectory_return = 0.0

        # Iterate through each time step in the trajectory
        for t in range(len(trajectory)):
            # Unpack the current step
            _, action, reward, _, _, all_q_values, _ = trajectory[t]

            discounted_weighted_reward = weights[t] * (discount_factor ** t) * reward

            # Accumulate to trajectory return
            trajectory_return += discounted_weighted_reward

        # Add this trajectory's return to total WIS return
        total_wis_return += trajectory_return

    return total_wis_return, rho_table


def stepPHWIS_estimator(test_trajectories):

    # orginize trajectories in a dict where key is length, and value is a list of trajectories of that length
    trajectories_by_length = {}
    for traj in test_trajectories:
        length = len(traj)
        if length not in trajectories_by_length:
            trajectories_by_length[length] = []
        trajectories_by_length[length].append(traj)

    total_trajectories = len(test_trajectories)

    # iterate over dict
    phwis_return = 0.0
    importance_weights_lst = []
    for length, trajectories in trajectories_by_length.items():

        # estimate the wis return for trajectories with length=length
        wis_return, importance_weights = stepWIS_estimator(trajectories)

        phwis_return += (len(trajectories)/total_trajectories) * wis_return
        importance_weights_lst.append(importance_weights)

    return phwis_return, importance_weights_lst



def calculate_ess(importance_weights):

    ess_lst = []
    EPSILON = 1e-10

    final_rhos = []
    for l in range(len(importance_weights)): # trajectory length
        for j in range(len(importance_weights[l])): # step

            step_rhos = importance_weights[l][j]
            final_rhos.append(step_rhos[-1])


    W = np.array(final_rhos)
    ess = (W.sum() ** 2) / (np.sum(W ** 2) + EPSILON)
    ess_lst.append(ess)

    return ess_lst

def bootstrap_wis(test_results, testReplayBuffer, b_policy, B, sample_size):
    phwis_values = []
    importance_weights_dct = {} # For each bootstrap sample, save the importance_weights
    ess_dct = {} # for each bootstrap sample, save the ess
    for i in tqdm(range(B), desc="Bootstrap sample"):
        test_trajectories = calc_trajectories(test_results, testReplayBuffer, b_policy, random_sampling=True, sample_size=sample_size)
        phwis_return, importance_weights = stepPHWIS_estimator(test_trajectories)
        phwis_values.append(phwis_return)
        importance_weights_dct[i] = importance_weights
        ess_dct[i] = calculate_ess(importance_weights)

    return phwis_values, importance_weights_dct, ess_dct



def naive_baseline_evaluation(testReplayBuffer, b_policy, B, sample_size, sequence_test_params,
                                        bins_vaso, bins_iv, action_vaso_to_optimal_dose, action_iv_fluids_to_optimal_dose,
                                        age_bins, age_labels, outcome_var):

    ZERO_DOSE_AGENT = ZeroDoseAgent(action_dim=config.ACTION_DIM, epsilon=0.0001, device=config.DEVICE)
    MAX_DOSE_AGENT = MaxDoseAgent(action_dim=config.ACTION_DIM, epsilon=0.0001, device=config.DEVICE)
    RANDOM_AGENT = RandomAgent(action_dim=config.ACTION_DIM, device=config.DEVICE)


    importance_weights_res = {}

    agents_dct = { "Zero Dose": ZERO_DOSE_AGENT, "Max Dose": MAX_DOSE_AGENT, "Random": RANDOM_AGENT}
    results = {}
    ess = {}

    for agent_name, agent in agents_dct.items():
        print(agent_name)

        test_results = get_test_results(agent, testReplayBuffer, sequence_test_params,
                                        bins_vaso, bins_iv, action_vaso_to_optimal_dose, action_iv_fluids_to_optimal_dose,
                                        age_bins, age_labels, outcome_var=outcome_var)


        values, importance_weights, ess_dct = bootstrap_wis(test_results, testReplayBuffer, b_policy, B=B, sample_size=sample_size)

        importance_weights_res[agent_name] = importance_weights
        ess[agent_name] = ess_dct


        results[agent_name] = values

    return results, importance_weights_res, ess
