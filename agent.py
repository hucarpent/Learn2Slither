import torch
from torch import nn
from torch import optim
import numpy as np
import copy
import os


class ReplayBuffer:
    def __init__(self, capacity, state_dim, device):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, 1), dtype=np.int64)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.uint8)

    def add(self, state, action, reward, done, next_state):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = int(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.states[ind]).to(self.device),
            torch.LongTensor(self.actions[ind]).to(self.device),
            torch.FloatTensor(self.rewards[ind]).squeeze(1).to(self.device),
            torch.BoolTensor(self.dones[ind]).squeeze(1).to(self.device),
            torch.FloatTensor(self.next_states[ind]).to(self.device)
        )

    def __len__(self):
        return self.size


class Network(nn.Module):

    def __init__(self, num_hidden_layers=3,
                 hidden_layer_sizes=[128, 128, 128],
                 activation='relu', input_size=20):
        super(Network, self).__init__()

        layers = []
        if num_hidden_layers > 0:
            layers.append(nn.Linear(input_size, hidden_layer_sizes[0]))
            layers.append(self._get_activation(activation))

            for i in range(num_hidden_layers - 1):
                layers.append(
                    nn.Linear(hidden_layer_sizes[i], hidden_layer_sizes[i + 1])
                )
                layers.append(self._get_activation(activation))

            layers.append(nn.Linear(hidden_layer_sizes[-1], 4))
        else:
            layers.append(nn.Linear(input_size, 4))

        self.model = nn.Sequential(*layers)

    def _get_activation(self, name):
        if name == 'relu':
            return nn.ReLU()
        elif name == 'tanh':
            return nn.Tanh()
        elif name == 'sigmoid':
            return nn.Sigmoid()
        else:
            return nn.ReLU()

    def forward(self, x):
        return self.model(x)


class Agent:
    DEFAULT_LEARNING_RATE = 0.01
    DEFAULT_GAMMA = 0.99
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_MEMORY_SIZE = 10000
    DEFAULT_TARGET_UPDATE_FREQUENCY = 100
    DEFAULT_MODEL_PATH = 'models/model.pth'
    DEFAULT_NUM_HIDDEN_LAYERS = 2
    DEFAULT_HIDDEN_LAYER_SIZE = 64
    DEFAULT_ACTIVATION = 'relu'
    DEFAULT_TEMPERATURE = 0.5
    VALID_ACTIVATIONS = ['relu', 'tanh', 'sigmoid']

    def __init__(self):
        self.learning_rate = self.DEFAULT_LEARNING_RATE
        self.discount_factor = self.DEFAULT_GAMMA
        self.batch_size = self.DEFAULT_BATCH_SIZE
        self.memory_size = self.DEFAULT_MEMORY_SIZE
        self.target_update_interval = self.DEFAULT_TARGET_UPDATE_FREQUENCY
        self.model_path = self.DEFAULT_MODEL_PATH
        self.mode = 'train'
        self.num_hidden_layers = self.DEFAULT_NUM_HIDDEN_LAYERS
        self.hidden_layer_size = self.DEFAULT_HIDDEN_LAYER_SIZE
        self.hidden_layer_sizes = (
            [self.DEFAULT_HIDDEN_LAYER_SIZE] * self.DEFAULT_NUM_HIDDEN_LAYERS
        )
        self.activation = self.DEFAULT_ACTIVATION
        self.temperature = self.DEFAULT_TEMPERATURE

        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )

    def _validate_float(self, params, key, attr_name, errors, min_val=None,
                        max_val=None, error_type='float'):
        if key in params:
            try:
                value = float(params[key])
                setattr(self, attr_name, value)
                if min_val is not None and value <= min_val:
                    errors[key] = f'must be > {min_val}'
                elif max_val is not None and value > max_val:
                    errors[key] = f'must be ≤ {max_val}'
                elif (min_val is not None and max_val is not None and
                      not (min_val < value <= max_val)):
                    errors[key] = f'must be {min_val}-{max_val}'
            except ValueError:
                errors[key] = f'must be a {error_type}'

    def _validate_int(self, params, key, attr_name, errors,
                      min_val=None, max_val=None, valid_flag=None):
        if key in params:
            try:
                value = int(params[key])
                setattr(self, attr_name, value)
                is_valid = True
                if min_val is not None and value < min_val:
                    errors[key] = f'must be ≥ {min_val}'
                    is_valid = False
                elif max_val is not None and value > max_val:
                    errors[key] = f'must be ≤ {max_val}'
                    is_valid = False
                if valid_flag is not None:
                    valid_flag[0] = is_valid
                return is_valid
            except ValueError:
                errors[key] = 'must be an int'
                if valid_flag is not None:
                    valid_flag[0] = False
                return False
        return True

    def validate(self, params):
        errors = {key: '' for key in params.keys()}

        batch_size_valid = [True]
        memory_size_valid = [True]
        num_hidden_layers_valid = [True]
        hidden_layer_size_valid = [True]
        activation_valid = True

        self._validate_float(params, 'learning_rate', 'learning_rate',
                             errors, min_val=0)
        self._validate_float(params, 'gamma', 'discount_factor', errors,
                             min_val=0, max_val=1)
        self._validate_int(params, 'batch_size', 'batch_size', errors,
                           min_val=1, valid_flag=batch_size_valid)
        self._validate_int(params, 'memory_size', 'memory_size', errors,
                           min_val=1, valid_flag=memory_size_valid)
        self._validate_int(params, 'target_update_frequency',
                           'target_update_interval', errors, min_val=1)
        self._validate_int(params, 'num_hidden_layers', 'num_hidden_layers',
                           errors, min_val=0,
                           valid_flag=num_hidden_layers_valid)

        if 'hidden_layer_size' in params and num_hidden_layers_valid[0]:
            self._validate_int(params, 'hidden_layer_size',
                               'hidden_layer_size', errors, min_val=1,
                               valid_flag=hidden_layer_size_valid)
            if hidden_layer_size_valid[0]:
                self.hidden_layer_sizes = (
                    [self.hidden_layer_size] * self.num_hidden_layers
                )

        if 'activation' in params:
            self.activation = params['activation']

        self._validate_float(params, 'temperature', 'temperature',
                             errors, min_val=0)
        if 'model_path' in params:
            self.model_path = params['model_path']
            if not self.model_path:
                errors['model_path'] = 'cannot be empty'
            elif not os.path.exists(self.model_path):
                errors['model_path'] = 'file does not exist'
            elif self.mode == 'test':
                if (num_hidden_layers_valid[0] and
                        hidden_layer_size_valid[0] and activation_valid):
                    try:
                        detected_input_size = 20
                        try:
                            state_dict = torch.load(
                                self.model_path, map_location=self.device
                            )
                            first_layer_key = None
                            for key in state_dict.keys():
                                if ('weight' in key and
                                        ('0' in key or 'model.0' in key)):
                                    first_layer_key = key
                                    break
                            if first_layer_key:
                                detected_input_size = (
                                    state_dict[first_layer_key].shape[1]
                                )
                        except Exception:
                            pass

                        test_network = Network(
                            num_hidden_layers=self.num_hidden_layers,
                            hidden_layer_sizes=self.hidden_layer_sizes,
                            activation=self.activation,
                            input_size=detected_input_size
                        ).to(self.device)
                        state_dict = torch.load(
                            self.model_path, map_location=self.device
                        )
                        test_network.load_state_dict(state_dict)
                        del test_network
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception as e:
                        error_msg = str(e)
                        if 'pop from empty list' in error_msg:
                            errors['model_path'] = (
                                'invalid or corrupted model file'
                            )
                        elif ('size mismatch' in error_msg.lower() or
                              'unexpected key' in error_msg.lower()):
                            errors['model_path'] = (
                                'model architecture mismatch'
                            )
                        elif ('not a zip file' in error_msg.lower() or
                              'invalid file' in error_msg.lower()):
                            errors['model_path'] = (
                                'not a valid PyTorch model file'
                            )
                        else:
                            short_error = error_msg.split('\n')[0][:50]
                            errors['model_path'] = (
                                f'invalid model: {short_error}'
                            )

        if batch_size_valid and memory_size_valid:
            if self.batch_size > self.memory_size:
                errors['batch_size'] = (
                    f'must be ≤ memory ({self.memory_size})'
                )

        return errors

    def build(self):
        if self.mode == 'train':
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self.target_update_count = 0
            self.memory = ReplayBuffer(self.memory_size, 20, self.device)

            self.q_network = Network(
                num_hidden_layers=self.num_hidden_layers,
                hidden_layer_sizes=self.hidden_layer_sizes,
                activation=self.activation
            ).to(self.device)
            self.target_q_network = copy.deepcopy(self.q_network)
            self.target_q_network.eval()
            self.optimizer = optim.Adam(
                self.q_network.parameters(), lr=self.learning_rate
            )
            self.criterion = nn.MSELoss()
        elif self.mode == 'test':
            detected_input_size = 20
            if os.path.exists(self.model_path):
                try:
                    state_dict = torch.load(self.model_path,
                                            map_location=self.device)
                    first_layer_key = None
                    for key in state_dict.keys():
                        if ('weight' in key and
                                ('0' in key or 'model.0' in key)):
                            first_layer_key = key
                            break
                    if first_layer_key:
                        input_size = state_dict[first_layer_key].shape[1]
                        detected_input_size = input_size
                except Exception:
                    pass

            self.q_network = Network(
                num_hidden_layers=self.num_hidden_layers,
                hidden_layer_sizes=self.hidden_layer_sizes,
                activation=self.activation,
                input_size=detected_input_size
            ).to(self.device)
            try:
                if os.path.exists(self.model_path):
                    self.q_network.load_state_dict(
                        torch.load(self.model_path, map_location=self.device)
                    )
                else:
                    print(
                        f"Warning: Model not found at {self.model_path}, "
                        f"using random weights"
                    )
            except Exception as e:
                error_msg = str(e)
                if 'pop from empty list' in error_msg:
                    raise ValueError(
                        "Invalid or corrupted model file. "
                        "Please select a valid model."
                    )
                elif ('size mismatch' in error_msg.lower() or
                      'unexpected key' in error_msg.lower()):
                    raise ValueError(
                        "Model architecture mismatch. The model doesn't match "
                        "the current network configuration."
                    )
                elif ('not a zip file' in error_msg.lower() or
                      'invalid file' in error_msg.lower()):
                    raise ValueError(
                        "Not a valid PyTorch model file. "
                        "Please select a .pth file."
                    )
                else:
                    raise ValueError(f"Error loading model: {error_msg}")
            self.q_network.eval()
            self.target_q_network = copy.deepcopy(self.q_network)

    def act(self, state):

        state = np.array(state, dtype=np.float32)

        with torch.no_grad():
            q_values = self.q_network(
                torch.FloatTensor(state).unsqueeze(0).to(self.device)
            )
            q_values = q_values.squeeze(0)

        if self.temperature > 0:
            q_scaled = q_values / self.temperature
            probabilities = torch.softmax(q_scaled, dim=0)
            action = torch.multinomial(probabilities, 1).item()
        else:
            action = torch.argmax(q_values).item()

        return action

    def remember(self, state, action, reward, done, next_state):
        if self.mode == 'train':
            self.memory.add(state, action, reward, done, next_state)

    def train(self):
        if self.mode != 'train':
            return

        if len(self.memory) < self.batch_size:
            return {'q_values_sum': 0.0, 'loss': 0.0}

        states, actions, rewards, dones, next_states = (
            self.memory.sample(self.batch_size)
        )

        q_values = self.q_network(states)
        chosen_q_values = q_values.gather(1, actions).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_q_network(next_states)
            max_next_q_values = next_q_values.max(dim=1)[0]
            target_q_values = (
                rewards + self.discount_factor * max_next_q_values * (~dones)
            )

        loss = self.criterion(chosen_q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.q_network.parameters(), max_norm=1.0
        )
        self.optimizer.step()

        self.target_update_count += 1
        if self.target_update_count == self.target_update_interval:
            self.target_q_network.load_state_dict(self.q_network.state_dict())
            self.target_update_count = 0

        return {'q_values_sum': q_values.sum().item(), 'loss': loss.item()}
