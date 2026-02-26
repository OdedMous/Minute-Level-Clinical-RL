
import torch
import numpy as np
import torch.nn as nn
from tqdm import tqdm
import torch.optim as optim
import torch.nn.functional as F
from networks import EncoderBasedNetwork, FCBasedNetwork



class DDQNAgent(nn.Module):

      def __init__(self, net_params, device="cpu"):
          super().__init__()

          self.device = device

          self.model_type = net_params["TYPE"]

          # Initialize Q-networks
          if net_params["TYPE"] == "Encoder":
             self.online_q_network = EncoderBasedNetwork(state_dim=net_params["STATE_DIM"], embed_dim=net_params["EMBED_DIM"], action_dim=net_params["ACTION_DIM"], sequence_length=net_params["SEQUENCE_LENGTH"], num_layers=net_params["NUM_LAYERS"], nhead=net_params["NUM_HEADS"],
                                                          pos_embedding_type=net_params["pos_embedding_type"],
                                                          encoder_linear_dim=net_params["encoder_linear_dim"], pooling_strategy=net_params["pooling_strategy"]).to(self.device)
             self.target_q_network = EncoderBasedNetwork(state_dim=net_params["STATE_DIM"], embed_dim=net_params["EMBED_DIM"], action_dim=net_params["ACTION_DIM"], sequence_length=net_params["SEQUENCE_LENGTH"], num_layers=net_params["NUM_LAYERS"], nhead=net_params["NUM_HEADS"],
                                                          pos_embedding_type=net_params["pos_embedding_type"],
                                                          encoder_linear_dim=net_params["encoder_linear_dim"], pooling_strategy=net_params["pooling_strategy"]).to(self.device)



          else: # "FC"
            self.online_q_network = FCBasedNetwork(net_params["STATE_DIM"], net_params["ACTION_DIM"], net_params["HIDDEN_DIM"], net_params["DROPOUT_PROB"]).to(self.device)
            self.target_q_network = FCBasedNetwork(net_params["STATE_DIM"], net_params["ACTION_DIM"], net_params["HIDDEN_DIM"], net_params["DROPOUT_PROB"]).to(self.device)


          # Copy the weights of the main network to the target network
          self.target_q_network.load_state_dict(self.online_q_network.state_dict())

      def get_attention_weights(self, state):
          if self.model_type == "Encoder":
             return self.online_q_network.get_attention_weights(state)
          else:
             print("Use Encoder model to obtaine attention weight")
             return None

      def hard_update(self,
                      q_network_1: nn.Module,
                      q_network_2: nn.Module)-> None:
          """In-place, hard-update of q_network_1 parameters with parameters from q_network_2."""
          q_network_1.load_state_dict(q_network_2.state_dict())

      def soft_update(self,
                      q_network_1: nn.Module,
                      q_network_2: nn.Module,
                      tau: float) -> None:
          """In-place, soft-update of q_network_1 parameters with parameters from q_network_2."""
          for p1, p2 in zip(q_network_1.parameters(), q_network_2.parameters()):
              p1.data.copy_(tau * p2.data + (1 - tau) * p1.data)

      def select_greedy_actions(self, s: torch.Tensor, q_network: nn.Module) -> torch.Tensor:
          """Select the greedy action for the current state given some Q-network."""
          _, greedy_a = q_network(s)["logits"].max(dim=1, keepdim=True)
          return greedy_a

      def calc_target_q_val(self,
                            next_s: torch.Tensor,
                            greedy_a: torch.Tensor,
                            r: torch.Tensor,
                            dones: torch.Tensor,
                            gamma: float,
                            q_network: nn.Module) -> torch.Tensor:
          """Compute the Q-values by evaluating the actions given the current states and Q-network."""
          with torch.no_grad():
               next_q_values = q_network(next_s)["logits"].gather(dim=1, index=greedy_a).squeeze(1)
               target_q_values = r + (gamma * next_q_values * (1 - dones))
          return target_q_values


      def target_q_learning(self,
                            next_s: torch.Tensor,
                            r: torch.Tensor,
                            dones: torch.Tensor,
                            gamma: float,
                            q_network: nn.Module) -> torch.Tensor:
          """Q-Learning update with explicitly decoupled action selection and evaluation steps."""
          greedy_a = self.select_greedy_actions(next_s, q_network)
          target_q_values = self.calc_target_q_val(next_s, greedy_a, r, dones, gamma, q_network)
          return target_q_values


      def target_double_q_learning(self,
                                   next_s: torch.Tensor,
                                  r: torch.Tensor,
                                  dones: torch.Tensor,
                                  gamma: float,
                                  q_network_1: nn.Module,
                                  q_network_2: nn.Module) -> torch.Tensor:
          """Double Q-Learning uses Q-network 1 to select actions and Q-network 2 to evaluate the selected actions."""
          greedy_a = self.select_greedy_actions(next_s, q_network_1)
          target_q_values = self.calc_target_q_val(next_s, greedy_a, r, dones, gamma, q_network_2)
          return target_q_values

      def cql_loss_function(self, raw_q_val, s_q_val):
          """Computes the CQL loss for a batch of Q-values and actions."""
          logsumexp = torch.logsumexp(raw_q_val, dim=1)

          return (logsumexp - s_q_val).mean()


      def inference(self, s):
          """
          Givan a state, returns
               1. the action with the maximum q value
               2. the maximum q value
               3. all q-values
               4. action probabilities
               4. poold output (embedding of the state)
          """
          self.online_q_network.eval()

          s = torch.tensor(s, dtype=torch.float32).to(self.device)

          output = self.online_q_network(s)
          all_q_values = output["logits"]
          max_q, greedy_a = all_q_values.max(dim=1, keepdim=True)


          probs = F.softmax(all_q_values, dim=1)

          output = {"action": greedy_a.squeeze(1).detach().cpu().numpy(),
                    "q_value": max_q.squeeze(1).detach().cpu().numpy(),
                    "all_q_values": all_q_values.squeeze(1).detach().cpu().numpy(),
                    "probs": probs.squeeze(0).detach().cpu().numpy(),
                    "embedding": output["pooled_output"].squeeze(1).detach().cpu().numpy()
                    }

          return output

      def train(self,
                training_params,
                ReplayBuffer):

          loss_lst = []
          q_lst = []
          target_q_lst = []
          cql_error_lst = []
          bellman_error_lst = []
          per_error_lst = []
          reward_lst = []
          died_lst = []
          dones_lst = []

          # Training loop
          self.online_q_network.train()
          optimizer = optim.Adam(self.online_q_network.parameters(), lr=training_params["LEARNING_RATE"])


          for i in tqdm(range(training_params["NUM_STEPS"])):

              # Sample a batch of transitions
              batch = ReplayBuffer.sample()
              s, a, next_s, r, dones, meta_data = batch

              s = torch.tensor(s, dtype=torch.float32).to(self.device)
              a = torch.tensor(a, dtype=torch.long).to(self.device)
              next_s = torch.tensor(next_s, dtype=torch.float32).to(self.device)
              r = torch.tensor(r, dtype=torch.float32).to(self.device)
              dones = torch.tensor(dones, dtype=torch.float32).to(self.device)

              # Calculate current and next state-action value: Q(s,a) and Q(next_s,a)
              raw_q_values = self.online_q_network(s)["logits"]
              q_values = raw_q_values.gather(1, a.unsqueeze(1)).squeeze(1) # select q values for the spesific given actions, for each state in the batch

              # Target Q value
              #target_q_values = target_q_learning(next_s, r, dones, GAMMA, self.target_q_network)
              target_q_values = self.target_double_q_learning(next_s,
                                                              r,
                                                              dones,
                                                              training_params["GAMMA"],
                                                              self.online_q_network,
                                                              self.target_q_network)



              # Loss
              td_errors = torch.square(target_q_values - q_values)
              td_error = torch.mean(td_errors) # bellman_loss = mse_loss(q_values, target_q_values)

              cql_loss = self.cql_loss_function(raw_q_values, q_values)

              # Loss
              if training_params["USE_PER"]:
                  per_error = torch.mean(td_errors * torch.tensor(ReplayBuffer.get_imp_weights()).to(self.device))
                  loss = per_error  + training_params["CQL_WEIGHT"] * cql_loss
              else:
                  loss = td_error  + training_params["CQL_WEIGHT"] * cql_loss

              # Save information
              cql_error_lst.append(cql_loss.item())
              bellman_error_lst.append(td_error.item())
              loss_lst.append(loss.item())
              q_lst.append(q_values.mean().item())
              target_q_lst.append(target_q_values.mean().item())
              reward_lst.append(r.mean().item())
             # died_lst.append((meta_data["HospitalDischargeType"]==0).sum()) # hide this to enable the GridWOrld problem
              dones_lst.append(dones.sum().item())

              # Train step
              optimizer.zero_grad()
              loss.backward()
              optimizer.step()

              # Update target network
              # if i % C == 0:
              #    hard_update(self.target_q_network, self.online_q_network)

              self.soft_update(self.target_q_network, self.online_q_network, training_params["TAU"])

              # if dones.any():
              #    break

              # Update imp weights for PER
              if training_params['USE_PER']:
                per_error_lst.append(per_error.item())
                ReplayBuffer.update_imp_weights(td_errors)


          results = {"loss_lst":loss_lst, "q_lst":q_lst, "target_q_lst":target_q_lst, "cql_error_lst":cql_error_lst, "bellman_error_lst":bellman_error_lst, "reward_lst": reward_lst,"per_error_lst":per_error_lst, "died_lst":died_lst, "dones_lst":dones_lst}
          return results



class SLAgent(nn.Module):

      def __init__(self, net_params, device="cpu"):
          super().__init__()

          self.device = device

          self.model_type = net_params["TYPE"]

          if net_params["TYPE"] == "Encoder":
             self.network = EncoderBasedNetwork(state_dim=net_params["STATE_DIM"], embed_dim=net_params["EMBED_DIM"],
                                                 action_dim=net_params["ACTION_DIM"], sequence_length=net_params["SEQUENCE_LENGTH"], num_layers=net_params["NUM_LAYERS"], nhead=net_params["NUM_HEADS"],
                                                          pos_embedding_type=net_params["pos_embedding_type"],
                                                          encoder_linear_dim=net_params["encoder_linear_dim"],
                                                          pooling_strategy=net_params["pooling_strategy"]).to(self.device)
          else: # "FC"
            self.network = FCBasedNetwork(net_params["STATE_DIM"], net_params["ACTION_DIM"], net_params["HIDDEN_DIM"], net_params["DROPOUT_PROB"]).to(self.device)


      def get_attention_weights(self, state):
          if self.model_type == "Encoder":
             return self.network.get_attention_weights(state)
          else:
             print("Use Encoder model to obtaine attention weight")
             return None


      def inference(self, s):
          """
          Givan a state, returns
               1. the action with the maximum logit
               2. the value of the max logit
               3. all actions logits
               4. poold output (embedding of the state)
          """
          self.network.eval()

          s = torch.tensor(s, dtype=torch.float32).to(self.device)
          output = self.network(s)
          logits = output["logits"]
          max_logit, greedy_a = logits.max(dim=1, keepdim=True)
          probs = F.softmax(logits, dim=1)

          output = {"action": greedy_a.squeeze(1).cpu().numpy(),
                    "max_logit": max_logit.squeeze(1).cpu().numpy(),
                    "all_logits": logits.squeeze(1).cpu().numpy(),
                    "probs": probs.squeeze(0).cpu().numpy(),
                    "embedding": output["pooled_output"].squeeze(1).cpu().numpy()
                    }

          return output


      def train(self,
                training_params,
                ReplayBuffer):

          loss_lst = []

          # Training loop
          self.network.train()
          optimizer = optim.Adam(self.network.parameters(), lr=training_params["LEARNING_RATE"])


          for i in tqdm(range(training_params["NUM_STEPS"])):

              # Sample a batch of transitions
              batch = ReplayBuffer.sample()
              s, a, _ , _ , _, _ = batch

              s = torch.tensor(s, dtype=torch.float32).to(self.device)
              a = torch.tensor(a, dtype=torch.long).to(self.device)


              logits = self.network(s)["logits"]


              loss = F.cross_entropy(logits, a)

              # Save information
              loss_lst.append(loss.item())

              # Train step
              optimizer.zero_grad()
              loss.backward()
              optimizer.step()


          results = {"loss_lst":loss_lst}
          return results



class RandomAgent(nn.Module):

      def __init__(self, action_dim, device="cpu"):
          super().__init__()

          self.device = device
          self.action_dim = action_dim


      def inference(self, s):
          """
          """
          # choose randomly an action between [0, action_dim]
          probs = np.ones((s.shape[0], self.action_dim)) / self.action_dim  # Uniform probabilities
          action = np.random.randint(0, self.action_dim, size=s.shape[0])
          return {"action": action, "probs": probs}


class ZeroDoseAgent:
    def __init__(self, action_dim, epsilon=0.1, device="cpu"):
        """
        Initialize the MinDoseAgent.

        Args:
            action_dim (int): Number of actions.
            epsilon (float): Probability of exploring (choosing a random action other than action 0).
            device (str): Device to use, e.g., "cpu" or "cuda".
        """
        self.device = device
        self.action_dim = action_dim
        self.epsilon = epsilon

    def inference(self, s):
        """
        Perform inference to choose an action.

        Args:
            s (np.ndarray): Input state(s).

        Returns:
            probs (np.ndarray): Action probabilities for each input state.
            action (np.ndarray): Selected actions for each input state.
        """
        batch_size = s.shape[0]

        # Initialize probabilities with epsilon distributed among non-zero actions
        probs = np.full((batch_size, self.action_dim), self.epsilon / (self.action_dim - 1))
        probs[:, 0] = 1 - self.epsilon  # Assign 1-epsilon probability to action 0

        # Sample actions based on the probabilities
        action = np.array([np.random.choice(self.action_dim, p=probs[i]) for i in range(batch_size)])

        return {"action": action, "probs": probs}


class MaxDoseAgent:
    def __init__(self, action_dim, epsilon=0.1, device="cpu"):
        """
        Initialize the MinDoseAgent.

        Args:
            action_dim (int): Number of actions.
            epsilon (float): Probability of exploring (choosing a random action other than action 0).
            device (str): Device to use, e.g., "cpu" or "cuda".
        """
        self.device = device
        self.action_dim = action_dim
        self.epsilon = epsilon

    def inference(self, s):
        """
        Perform inference to choose an action.

        Args:
            s (np.ndarray): Input state(s).

        Returns:
            probs (np.ndarray): Action probabilities for each input state.
            action (np.ndarray): Selected actions for each input state.
        """
        batch_size = s.shape[0]

        # Initialize probabilities with epsilon distributed among non-zero actions
        probs = np.full((batch_size, self.action_dim), self.epsilon / (self.action_dim - 1))
        probs[:, -1] = 1 - self.epsilon  # Assign 1-epsilon probability to the last action (which is the max action)

        # Sample actions based on the probabilities
        action = np.array([np.random.choice(self.action_dim, p=probs[i]) for i in range(batch_size)])

        return {"action": action, "probs": probs}
