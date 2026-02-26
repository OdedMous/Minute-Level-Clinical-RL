import numpy as np

class SepsisReplayBuffer:
    """Fixed-size buffer to generate experience (transitions) tuples."""

    def __init__(self, data, data_raw, state_vars, time_column_name, batch_size: int, per_flag: bool) -> None:
        """
        Initialize a SepsisReplayBuffer object.

        Parameters:
        -----------
        data : pd.DataFrame
            The dataset containing the state variables, action, and reward columns.
        data_raw : pd.DataFrame
            The original unprocessed data.
        state_vars : list
            List of state variable names.
        time_column_name : str
            Name of the column containing time information.
        batch_size (int): size of each training batch
        per_flag (bool): flag to indicate if Prioritized Experience Replay is used
        """

        self._data = data
        self._data_raw = data_raw  # original data, with no normalization etc.
        self._batch_size = batch_size
        self._state_vars = state_vars
        self._data_indices = np.array(data.index)

        # variable for iterator
        #self._current_index = 0

        # Identify the row with the last time_offset for each patient
        self._last_offset_indices = np.array(self._data.groupby('CaseID')[time_column_name].idxmax())

        # Exclude the last index for each patient from the potential indices to sample
        self._potential_indices = np.array(list(set(self._data.index) - set(self._last_offset_indices)))

        #
        self._sampled_indices = None
        self.per_flag = per_flag

        # PER important weights and params
        if self.per_flag:
            self.per_epsilon = 0.01 # A small constant to prevent zero probabilities
            self.beta_start = 0.9 # Controls the initial importance sampling (IS) weights adjustment for reducing bias.
            self.per_alpha = 0.6 # Controls how much prioritization to apply. A value of 0 corresponds to uniform sampling, and a value closer to 1 applies full prioritization.

            self.probabilities = np.abs(data["reward"].to_numpy())
            self.probabilities[self.probabilities == 0] = 1.0  # Avoid division by zero

            temp = 1.0 / self.probabilities
            temp[temp == float('Inf')] = 1.0
            self.imp_weight = np.power((1.0 / len(data) * temp), self.beta_start)

    def get_imp_weights(self):
        """Return the importance weights for the current batch"""
        imp_weights = self.imp_weight[self._sampled_indices] / np.max(self.imp_weight)
        imp_weights[np.isnan(imp_weights)] = 1
        imp_weights[imp_weights <= 0.001] = 0.001
        return imp_weights

    def update_imp_weights(self, td_errors):
        new_imp_weights = np.power((td_errors.detach().cpu().numpy() + self.per_epsilon), self.per_alpha)
        temp = 1.0 / new_imp_weights
        self.imp_weight[self._sampled_indices] = np.power(((1.0 / len(self.imp_weight)) * temp), self.beta_start)

    def __len__(self) -> int:
        return len(self._potential_indices)

    def unique_patients(self):
        return len(self._data["CaseID"].unique())

    def get_patients_ids(self):
        return self._data["CaseID"].unique()

    def get_states_table(self):
        return  self._data.iloc[self._potential_indices][self._state_vars]

    def get_next_states_table(self):
        return  self._data.iloc[self._potential_indices + 1][self._state_vars]

    def get_data(self):
        """Note that This will return all states of the patiants, including the last state of each patiant """
        return  self._data

    def get_action_table(self):
        return  self._data.iloc[self._potential_indices]["action"]

    def get_rewards_table(self):
        return  self._data.iloc[self._potential_indices]["reward"]

    def _get_batch_data(self, indices):
        """
        Internal function to retrieve and construct a batch of data.

        indices - a list of indices to retrieve data from. Should be a numpy array.
        """
        indices = np.array(indices)

        rows = self._data.iloc[indices]

        next_rows = self._data.iloc[indices + 1]

        s = rows[self._state_vars].to_numpy()
        a = rows["action"].to_numpy()
        next_s = next_rows[self._state_vars].to_numpy()
        r = next_rows["reward"].to_numpy()
        dones = np.isin(indices + 1, self._last_offset_indices).astype(float)

        if self._data_raw is None:
            original_vars = None
        else:
            original_vars = self._data_raw.iloc[indices]

        return s, a, next_s, r, dones, original_vars

    def __iter__(self):
        """
        Function for iterable option
        """
        self._current_index = 0
        return self

    def __next__(self):
        """
        Retrieve by order the next batch of samples from the buffer.
        """
        if self._current_index >= len(self._data):
            raise StopIteration

        # Calculate the number of remaining elements
        remaining_elements = len(self._data) - self._current_index
        # Adjust batch size to not exceed remaining elements
        batch_size = min(self._batch_size, remaining_elements)
        # Get a batch of indices based on current and batch size
        batch_indices = self._potential_indices[self._current_index : (self._current_index + batch_size)]

        # Construct result
        s, a, next_s, r, dones, original_vars = self._get_batch_data(batch_indices)

        # Update current index for next iteration
        self._current_index += batch_size

        return s, a, next_s, r, dones, original_vars

    def sample(self):
        """
        Given a dataframe, sample a batch of transition (samples of the form (s,a, next_s, r))

        Returns:
          s - numpy array of size (batch_size, state_dim)
          a - numpy array of size (batch_size,)
          next_s - numpy array of size (batch_size, state_dim)
          r - numpy array of size (batch_size,)
          dones - numpy array of size (batch_size,)
        """
        if self.per_flag:
            sampled_indices = np.random.choice(
                self._potential_indices,
                size=self._batch_size,
                p=self.imp_weight[self._potential_indices] / np.sum(self.imp_weight[self._potential_indices])
            )
        else:
            sampled_indices = np.random.choice(self._potential_indices, size=self._batch_size, replace=False)


        self._sampled_indices = sampled_indices

        # Get the batch data
        s, a, next_s, r, dones, original_vars = self._get_batch_data(sampled_indices)

        return s, a, next_s, r, dones, original_vars




class SequenceSepsisReplayBuffer:
    """Fixed-size buffer to generate experience (transitions) tuples."""

    def __init__(self, data, data_raw, state_vars, time_column_name, batch_size: int, sequence_length=60, per_flag=False) -> None:
        """
        Initialize a SequenceSepsisReplayBuffer object.

        Parameters:
        -----------
        data : pd.DataFrame
            The dataset containing the state variables, action, and reward columns.
        data_raw : pd.DataFrame
            The original unprocessed data.
        state_vars : list
            List of state variable names.
        time_column_name : str
            Name of the column containing time information.
        batch_size (int): size of each training batch
        per_flag (bool): flag to indicate if Prioritized Experience Replay is used
        """

        self._data = data
        self._data_raw = data_raw  # original data, with no normalization etc.
        self._batch_size = batch_size
        self._sequence_length = sequence_length
        self._state_vars = state_vars
        self._data_indices = np.array(data.index)


        # Identify the row with the last time_offset for each patient
        self._last_offset_indices = np.array(self._data.groupby('CaseID')[time_column_name].idxmax())

        self._potential_indices = np.array(list(set(self._data.index) - set(self._last_offset_indices)))

        self._potential_windows = self._generate_windows_indices()

        # PER important weights and params
        self._sampled_indices = None
        self.per_flag = per_flag

        if self.per_flag:
            self.per_epsilon = 0.01
            self.beta_start = 0.9
            self.per_alpha = 0.6

            self.probabilities = np.abs(data["reward"].to_numpy())
            self.probabilities[self.probabilities == 0] = 1.0  # Avoid division by zero

            temp = 1.0 / self.probabilities
            temp[temp == float('Inf')] = 1.0
            self.imp_weight = np.power((1.0 / len(data) * temp), self.beta_start)



    def get_imp_weights(self):
        """Return the importance weights for the current batch"""
        imp_weights = self.imp_weight[self._sampled_indices] / np.max(self.imp_weight)
        imp_weights[np.isnan(imp_weights)] = 1
        imp_weights[imp_weights <= 0.001] = 0.001
        return imp_weights

    def update_imp_weights(self, td_errors):
        new_imp_weights = np.power((td_errors.detach().cpu().numpy() + self.per_epsilon), self.per_alpha)
        temp = 1.0 / new_imp_weights
        self.imp_weight[self._sampled_indices] = np.power(((1.0 / len(self.imp_weight)) * temp), self.beta_start)

    def _generate_windows_indices(self):
        """
        Generate a list of tuples representing start and end indices for sliding windows.
        Note that we don't take the last index of each patient, cuz we use it as the next state.

        # Example with sequence_length=3:
        # -
        # - -
        # - - -
        #   - - -
        #     - - -

        Returns:
            list: List of tuples where each tuple is (start index, end index).
        """
        index_pairs = []

        # Iterate over each unique CaseID
        for case_id in self._data['CaseID'].unique():
            # Filter the DataFrame for the current CaseID
            case_df = self._data[self._data['CaseID'] == case_id]
            case_start_index = case_df.index[0]
            case_end_index = case_df.index[-1]
            case_length = case_end_index - case_start_index + 1

            # Initialize indices
            for i in range(case_length-1): # $$$$$$$$$$  for i in range(case_length)
                if i < self._sequence_length - 1:
                    start_index = case_start_index
                    end_index = case_start_index + i
                else:
                    start_index = case_start_index + i - self._sequence_length + 1
                    end_index = case_start_index + i

                index_pairs.append((start_index, end_index))

        return np.array(index_pairs)


    def __len__(self) -> int:
        return len(self._potential_indices)

    def unique_patients(self):
        return len(self._data["CaseID"].unique())

    def get_patients_ids(self):
        return self._data["CaseID"].unique()


    def get_states_table(self):
        """Get the states table.
        Notes:
        1. this function don't return the sequence states
        2. this function don't return the last state in each patient trajectory
        """
        return  self._data.iloc[self._potential_indices][self._state_vars]

    def get_next_states_table(self):
        return  self._data.iloc[self._potential_indices + 1][self._state_vars]

    def get_data(self):
        """Note that This will return all states of the patiants, including the last state of each patiant """
        return  self._data

    def get_action_table(self):
        return  self._data.iloc[self._potential_indices]["action"]

    def get_rewards_table(self):
        return  self._data.iloc[self._potential_indices]["reward"]


    def _get_batch_data(self, sequences_incids):
        """
        Optimized version of get_batch_data
        sequences_incids - a list of tuples (start_index, end_index) for each sequence.
        """
        current_s_idx = sequences_incids[:, 1]
        current_batch_size = len(sequences_incids)

        # 1. Vectorize the basic operations
        a_batch = self._data.iloc[current_s_idx]["action"].to_numpy()
        r_batch = self._data.iloc[current_s_idx + 1]["reward"].to_numpy()
        dones_batch = np.isin(current_s_idx + 1, self._last_offset_indices).astype(float)

        if self._data_raw is not None:
            original_vars_batch = self._data_raw.iloc[current_s_idx]

        # 2. Pre-allocate arrays
        s_batch = np.zeros((current_batch_size, self._sequence_length, len(self._state_vars)))
        next_s_batch = np.zeros((current_batch_size, self._sequence_length, len(self._state_vars)))

        # 3. Vectorized data extraction
        # Convert state variables to numpy array once
        state_vars_array = self._data[self._state_vars].to_numpy()

        # 4. Batch process sequences using array operations
        for i, (start_idx, end_idx) in enumerate(sequences_incids):
            # Calculate actual sequence length
            seq_len = end_idx - start_idx + 1
            pad_length_s = self._sequence_length - seq_len

            # Direct array indexing instead of DataFrame operations
            s_batch[i, pad_length_s:, :] = state_vars_array[start_idx:end_idx + 1]

            # For next state sequence
            next_start = start_idx + (1 if seq_len >= self._sequence_length else 0)
            next_seq_len = min(self._sequence_length, seq_len + 1)
            pad_length_next_s = self._sequence_length - next_seq_len

            next_s_batch[i, pad_length_next_s:, :] = state_vars_array[next_start:end_idx + 2]

        return s_batch, a_batch, next_s_batch, r_batch, dones_batch, original_vars_batch


    def __iter__(self):
        """
        Function for iterable option
        """
        self._current_index = 0
        return self

    def __next__(self):
        """
        Retrieve by order the next batch of samples from the buffer.
        """
        if self._current_index >= len(self._data):
            raise StopIteration

        # Calculate the number of remaining elements
        remaining_elements = len(self._data) - self._current_index
        # Adjust batch size to not exceed remaining elements
        batch_size = min(self._batch_size, remaining_elements)
        # Get a batch of indices based on current and batch size
        batch_indices = self._potential_windows[self._current_index : (self._current_index + batch_size)]

        # Construct result
        s, a, next_s, r, dones, original_vars = self._get_batch_data(batch_indices)

        # Update current index for next iteration
        self._current_index += batch_size

        return s, a, next_s, r, dones, original_vars


    def sample(self):
        """
        Sample a batch of sequences with Prioritized Experience Replay (if enabled).
        """
        if self.per_flag:
            # Use the index of the last state in each sequence for PER
            last_indices = self._potential_windows[:, 1]
            probabilities = self.imp_weight[last_indices] / np.sum(self.imp_weight[last_indices])

            # Sample sequences based on PER probabilities
            sampled_indices = np.random.choice(
                np.arange(len(self._potential_windows)), size=self._batch_size, p=probabilities
            )
        else:
            # Uniform random sampling
            sampled_indices = np.random.choice(
                np.arange(len(self._potential_windows)), size=self._batch_size, replace=False
            )

        sequences_indices = self._potential_windows[sampled_indices]
        s, a, next_s, r, dones, original_vars = self._get_batch_data(sequences_indices)

        # Save sampled indices for PER updates
        self._sampled_indices = sequences_indices[:, 1]  # Store the terminal indices of the sampled sequences
        return s, a, next_s, r, dones, original_vars