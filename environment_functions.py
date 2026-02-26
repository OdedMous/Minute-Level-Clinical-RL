from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import config

def split_data(df, outcome_var, train_p, val_p, test_p, random_state=None):
    """
    Splits the data into train, validation, and test sets based on given proportions.
    Notes:
    1) The records of a patient are assigned only to one set.
    2) We ensure that the proportionate of the outcome (survived/expired patients) is the same in all sets.
    """
    assert train_p + val_p + test_p == 1, "split proportions do not sum to 1"

    # Get unique patient IDs and outcome information
    unique_patients = df['CaseID'].unique()
    survival_per_id = df[["CaseID", outcome_var]].drop_duplicates(keep="first")[outcome_var]

    # Split data into train and remaining (val + test if val_p > 0, else just test)
    remaining_p = val_p + test_p
    train_patients, remaining_patients = train_test_split(
        unique_patients,
        test_size=remaining_p,
        stratify=survival_per_id,
        random_state=random_state
    )

    if val_p > 0:
        # Further split remaining into val and test if val_p > 0
        remaining_data = df[df['CaseID'].isin(remaining_patients)]
        survival_per_id = remaining_data[["CaseID", outcome_var]].drop_duplicates(keep="first")[outcome_var]
        val_ratio = val_p / remaining_p
        val_patients, test_patients = train_test_split(
            remaining_patients,
            test_size=(1 - val_ratio),
            stratify=survival_per_id,
            random_state=random_state
        )
    else:
        val_patients = []  # No validation set
        test_patients = remaining_patients

    # Create dataframes for each set
    train_data = df[df['CaseID'].isin(train_patients)].reset_index(drop=True)
    val_data = df[df['CaseID'].isin(val_patients)].reset_index(drop=True) if val_patients else None
    test_data = df[df['CaseID'].isin(test_patients)].reset_index(drop=True)

    return train_data, val_data, test_data

def create_bins_based_range(vector, range_start, range_end, num_bins):
    """"
    """

    # Calculate the width of each bin
    bin_width = (range_end - range_start) / num_bins

    # Create bins
    bins = [(range_start + i * bin_width, range_start + (i + 1) * bin_width) for i in range(num_bins)]

    # add the zero range
    bins = [(0,0)] + bins

    # Add an additional bin for values greater than range_end
    bins.append((range_end, np.inf))

    return bins


def create_bins_based_quantiles(vector, num_bins=5):
    # Calculate quantiles for the non-zero values
    non_zero_values = vector[vector > 0]

    if non_zero_values.empty:
        return [(0, 0), (0, np.inf)]

    # Use qcut to find the edges (retbins=True is cleaner than extracting from intervals)
    _, edges = pd.qcut(non_zero_values, q=num_bins, duplicates='drop', retbins=True)

    # Build the bins
    bins = [(0, 0)]

    # Ensure the first quantile bin starts immediately after 0 to avoid gaps
    # We use a very small epsilon or simply 0 if your data is strictly positive
    for i in range(len(edges) - 1):
        left = 0 if i == 0 else edges[i]
        right = edges[i+1]

        # On the last bin, set to infinity
        if i == len(edges) - 2:
            bins.append((left, np.inf))
        else:
            bins.append((left, right))

    return bins


def create_bins(df, column, binning_method, binning_params=None):
    """
    Create bins for a specified column in the dataframe using the given binning method.

    :param df: DataFrame containing the data.
    :param column: Column name for which to create bins.
    :param binning_method: Method to create bins ('range' or 'quantiles').
    :param binning_params: Dictionary containing parameters for binning method
    :return: List of bins.
    """
    if binning_method == 'range':
        return create_bins_based_range(df[column], **(binning_params or {}))
    elif binning_method == 'quantiles':
        return create_bins_based_quantiles(df[column], **(binning_params or {}))
    else:
        raise ValueError("Invalid binning_method. Choose 'range' or 'quantiles'.")


def discretization_based_bins(vector, bins):

    # Function to map values to bins
    def map_to_bins(value):
        for i, (start, end) in enumerate(bins):
            if start == end: # for example, in the case of range (0,0) we need to assign 0
               if value == start:
                  return i
               continue
            if start < value <= end:
               return i

    # Apply the mapping function to the vector series
    new_vector = vector.copy(deep=True)
    new_vector = new_vector.apply(map_to_bins)
    new_vector = new_vector.astype("object")

    return new_vector


def discretize_columns(df, bins_vaso, bins_iv):
    """
    Discretize 'amount_vaso' and 'amount_iv_fluids' columns using the provided bins.
    """
    df["action_vaso"] = discretization_based_bins(df["amount_vaso"], bins_vaso)
    df["action_iv_fluids"] = discretization_based_bins(df["amount_iv_fluids"], bins_iv)

def create_action_column(df, num_actions_vaso, num_actions_iv):
    """
    Map the discretized actions to a single action number.
    """
    action_combinations = [(i, j) for i in range(num_actions_vaso) for j in range(num_actions_iv)]
    actions_map = {combo: index for index, combo in enumerate(action_combinations)}

    def map_actions_to_number(row):
        return actions_map[(row["action_vaso"], row["action_iv_fluids"])]

    df['action'] = df.apply(map_actions_to_number, axis=1)

def discreteize_actions(df,
                       bins_vaso=None,
                       bins_iv=None,
                       binning_method_vaso='quantiles',
                       binning_method_iv='quantiles',
                       binning_params_vaso=None,
                       binning_params_iv=None):
    """
    Add "action_vaso", "action_iv_fluids" and "action" columns to the given dataframe.

    :param df: DataFrame containing the data.
    :param bins_vaso: Predefined bins for vaso, or None to create them.
    :param bins_iv: Predefined bins for IV fluids, or None to create them.
    :param binning_method_vaso: Method to create bins for vaso ('range' or 'quantiles').
    :param binning_method_iv: Method to create bins for IV fluids ('range' or 'quantiles').
    :param binning_params_vaso: Dictionary containing parameters for binning_method
    :param binning_params_iv: Dictionary containing parameters for binning_method
    :return: Tuple of bins for vaso and IV fluids.
    """
    # Create bins if they are not provided
    if bins_vaso is None:
        bins_vaso = create_bins(df, "amount_vaso", binning_method_vaso, binning_params_vaso)
    if bins_iv is None:
        bins_iv = create_bins(df, "amount_iv_fluids", binning_method_iv, binning_params_iv)

    # Discretize the amount columns
    discretize_columns(df, bins_vaso, bins_iv)

    # Map actions to a single action number
    create_action_column(df, len(bins_vaso), len(bins_iv))

    return bins_vaso, bins_iv



def lactate_reward(df):
    """
    Reward based on the change in lactate levels.
    """
    delta_lactate = df.groupby("CaseID")["Lactat (BGA)"].diff().fillna(0)
    reward = -np.tanh(delta_lactate)
    return reward

def map_trend_reward(df, target_mbp=65, alpha=0.9, beta=0.5):
    """
    Reward function based on changes in deviation from the target MAP.
    """
    # Calculate deviation and change in deviation per patient
    deviation_t = df.groupby("CaseID")['BloodPressureArterialMAP'].apply(lambda x: np.abs(x.rolling(window=5, min_periods=1).median() - target_mbp).fillna(0))

    delta_deviation = deviation_t.groupby("CaseID").apply(lambda x: x.diff().fillna(0))

    # Reset index to align with the original DataFrame
    deviation_t = deviation_t.reset_index(drop=True)
    delta_deviation = delta_deviation.reset_index(drop=True)

    # Apply the reward/penalty logic
    rewards = np.where(delta_deviation > 0, -alpha * deviation_t, beta * (deviation_t.shift(1, fill_value=0) - deviation_t))

    return rewards


def define_reward(df, df_raw):
    """
    Define the complete reward function by combining individual reward components and applying constants.
    """
    df['reward'] = np.zeros(len(df_raw))

    lactate_r = lactate_reward(df_raw)

    target_map = 65 # 65
    map_target_r = map_trend_reward(df_raw, target_mbp=target_map, alpha=2, beta=1) # alpha=2
    prospect_t_reward = df_raw["BloodPressureArterialMAP"].apply(lambda val: custom_reward_mbp(val, target_mbp=target_map))

    # Define constants for reward calculation
    C0 = 1
    C1 = 0.5
    C2 = 1.5

    # Combine all rewards with the constants and calculate the final reward
    df["reward"] =  C0 * prospect_t_reward + C1 * map_target_r + C2 * lactate_r

    # Clip rewards to range [-15, 15]
    df["reward"] = df["reward"].clip(lower=-15, upper=15)
    df['reward'] = df['reward'].astype("float64")

    df["reward0"] = C0 * prospect_t_reward
    df["reward1"] = C1 * map_target_r
    df["reward2"] = C2 * lactate_r

    return df



def state_normalization(df, train_means=None, train_stds=None, is_train=True):
    """
    Normalize the state variables.
    For the training set, compute and store the mean and std.
    For the test set, apply the mean and std from the training set.
    """
    means = {}
    stds = {}

    for var in config.STATE_VARS:
        if is_train:
            # Compute mean and std from the training set
            mean = df[var].mean()
            std = df[var].std()
            means[var] = mean
            stds[var] = std
        else:
            # Use the training set's mean and std
            mean = train_means[var]
            std = train_stds[var]

        # Standardize the variable
        df[var] = (df[var] - mean) / std

        # Optional: Scale to [0,1] range if needed (but keep in mind it alters the standardization)
        max_val = df[var].max()
        min_val = df[var].min()
        df[var] = (df[var] - min_val) / (max_val - min_val)

    return means, stds


def create_action_to_recommended_dosage(amounts_vec, bins):
    """
    Create a mapping between discrete actions to recommended dosages

    Return a list, where each position i contains the recommended dosage.
    In position 0 (action 0) the recommended dose is 0.
    In position 1 (action 1) the recommended dose is the median of values between 0 < amounts_vec <= t_lst[1]
    And so on
    """
    action_to_optimal_dose = []

    for start, end in bins:
        if start == end:
            action_to_optimal_dose.append(start)
        else:
            action_to_optimal_dose.append(np.median(amounts_vec[(amounts_vec > start) & (amounts_vec <= end)]))


    return action_to_optimal_dose

def enviroment_generation_for_train(train_data_raw,
                                    binning_method_vaso='quantiles',
                                    binning_method_iv='quantiles',
                                    binning_params_vaso=None,
                                    binning_params_iv=None):
    """
    1. Add action and reward column to the given data frame
    2. Normilize the state variables
    """

    train_data = train_data_raw.copy(deep=True)

    print("Discreteize Actions...")
    bins_vaso, bins_iv = discreteize_actions(train_data,
                                             binning_method_vaso=binning_method_vaso,
                                             binning_method_iv=binning_method_iv,
                                             binning_params_vaso=binning_params_vaso,
                                             binning_params_iv=binning_params_iv)

    print("Reward Generation...")
    define_reward(train_data)

    print("Normilize the state variables...")
    means, stds = state_normalization(train_data)

    # create mapping between discrete actions to recommended dosages
    action_vaso_to_optimal_dose = create_action_to_recommended_dosage(train_data["amount_vaso"], bins=bins_vaso)
    action_iv_fluids_to_optimal_dose = create_action_to_recommended_dosage(train_data["amount_iv_fluids"], bins=bins_iv)

    return train_data, means, stds, bins_vaso, bins_iv, action_vaso_to_optimal_dose, action_iv_fluids_to_optimal_dose

def environment_generation_for_tet(test_data_raw, means, stds, train_bins_vaso, train_bins_iv):

    test_data = test_data_raw.copy(deep=True)

    # discreteize based on the train quantiles
    _, _ = discreteize_actions(test_data, train_bins_vaso, train_bins_iv)

    define_reward(test_data)

    state_normalization(test_data, train_means=means, train_stds=stds)

    return test_data



def custom_reward_mbp(mbp, target_mbp=65, left_scale=1.5, right_scale=0.05): # left_scale=1.5, right_scale=0.05
    """
    Tanh-based reward function centered around target_mbp, with asymmetry in slope.

    Parameters:
    - mbp: float or np.ndarray, the mean blood pressure value(s).
    - target_mbp: float, the target mean blood pressure value where reward is maximized.
    - left_scale: float, controls the steepness on the left side (MBP < target_mbp).
    - right_scale: float, controls the steepness on the right side (MBP > target_mbp).

    Returns:
    - float or np.ndarray, the reward value with a peak at target_mbp.
    """
    # Calculate deviation from the target
    deviation = mbp - target_mbp

    # Scale factor based on whether deviation is on the left or right of target_mbp
    scale = np.where(deviation < 0, left_scale, right_scale)

    # Compute reward using a modified tanh, shifting range from (-1, 1) to (0, 1)
    reward = (1 - np.abs(np.tanh(deviation * scale)))

    return reward